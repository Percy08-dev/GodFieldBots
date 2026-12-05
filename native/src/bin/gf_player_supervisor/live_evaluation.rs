//! An evaluator has its own subreaper while the original trainer is parked.
use crate::{
    Result, invalid, monotonic,
    process::{CleanupClock, OwnedHost, enable_subreaper},
    records::{bits, bytes_sha, digest, hex, object, positive, text, uint},
};
use serde_json::{Value, json};
use std::{
    ffi::{OsStr, OsString},
    fs::File,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd, RawFd},
        unix::{fs::FileExt, process::CommandExt},
    },
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

const MAX_REQUEST: u64 = 16 * 1024 * 1024;
const MAX_REPLY: u64 = 16 * 1024 * 1024;
const REQUIRED_SEALS: i32 =
    libc::F_SEAL_SEAL | libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK;

pub(crate) fn validate_boundary(
    boundary: &Value,
    admission: &Value,
    operation_sha: &str,
) -> Result<()> {
    object(
        boundary,
        &[
            "schema_version",
            "kind",
            "operation_sha256",
            "admission_sha256",
            "run_id",
            "invocation_id",
            "generation",
            "generation_sha256",
            "inference_sha256",
            "source_manifest_sha256",
            "panel_sha256",
            "evaluation_id",
            "request_sha256",
            "retained_cuda_bytes",
            "evaluator_peak_cuda_bytes",
        ],
    )?;
    if boundary["schema_version"] != 2
        || boundary["kind"] != "rust-player-live-evaluation-boundary-v2"
        || boundary["operation_sha256"] != operation_sha
        || boundary["admission_sha256"] != digest(admission)
        || boundary["run_id"] != admission["run_id"]
        || boundary["invocation_id"] != admission["invocation_id"]
    {
        return Err(invalid(
            "parked evaluation differs from the original training invocation",
        ));
    }
    let generation = uint(&boundary["generation"])?;
    if generation == 0 {
        if !boundary["source_manifest_sha256"].is_null() {
            return Err(invalid("initial live checkpoint has no prior source"));
        }
    } else {
        hex(&boundary["source_manifest_sha256"], 64)?;
    }
    for key in [
        "generation_sha256",
        "inference_sha256",
        "panel_sha256",
        "request_sha256",
    ] {
        hex(&boundary[key], 64)?;
    }
    let id = text(&boundary["evaluation_id"])?;
    if id.len() != 36
        || !id.bytes().enumerate().all(|(index, byte)| match index {
            8 | 13 | 18 | 23 => byte == b'-',
            _ => byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte),
        })
    {
        return Err(invalid("canonical live evaluation UUID required"));
    }
    let retained = positive(&boundary["retained_cuda_bytes"])?;
    let evaluator = positive(&boundary["evaluator_peak_cuda_bytes"])?;
    if retained.checked_add(evaluator).is_none_or(|peak| {
        peak > admission["budget"]["managed_cuda_bytes"]
            .as_u64()
            .unwrap_or(0)
    }) {
        return Err(invalid(
            "co-resident evaluator exceeds original total CUDA grant",
        ));
    }
    Ok(())
}

fn read_bounded(file: &File, maximum: u64) -> Result<Vec<u8>> {
    let size = file.metadata()?.len();
    if !file.metadata()?.is_file() || size == 0 || size > maximum {
        return Err(invalid("bounded regular evaluation descriptor required"));
    }
    let mut bytes = vec![0; size as usize];
    file.read_exact_at(&mut bytes, 0)?;
    Ok(bytes)
}

fn readonly(file: &File) -> bool {
    let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
    flags >= 0 && flags & libc::O_ACCMODE == libc::O_RDONLY
}

fn inherit(command: &mut Command, fds: Vec<RawFd>) {
    // SAFETY: only direct FD syscalls and errno checks run between fork and exec.
    unsafe {
        command.pre_exec(move || {
            if libc::syscall(
                libc::SYS_close_range,
                3u32,
                u32::MAX,
                libc::CLOSE_RANGE_CLOEXEC,
            ) != 0
            {
                return Err(std::io::Error::last_os_error());
            }
            for fd in &fds {
                let flags = libc::fcntl(*fd, libc::F_GETFD);
                if flags < 0 || libc::fcntl(*fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
}

pub(crate) fn supervise(
    python: &str,
    fds: Vec<OwnedFd>,
    boundary: &Value,
    global: &Value,
    host_times: [f64; 5],
    nested_owner: &mut Option<Child>,
) -> Result<Value> {
    let files: [File; 4] = fds
        .into_iter()
        .map(File::from)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| {
            invalid("exact sealed launch, two readonly inference files and result FD required")
        })?;
    let [request, manifest, weights, reply] = &files;
    let seals = unsafe { libc::fcntl(request.as_raw_fd(), libc::F_GET_SEALS) };
    if seals < 0
        || seals & REQUIRED_SEALS != REQUIRED_SEALS
        || !readonly(manifest)
        || !readonly(weights)
        || !reply.metadata()?.is_file()
        || reply.metadata()?.len() != 0
    {
        return Err(invalid("live evaluation descriptor authority differs"));
    }
    let bytes = read_bounded(request, MAX_REQUEST)?;
    let request_sha = bytes_sha(&bytes);
    if boundary["request_sha256"] != request_sha {
        return Err(invalid("sealed request differs from parked boundary"));
    }
    let data: Value =
        serde_json::from_slice(&bytes).map_err(|_| invalid("invalid evaluation launch"))?;
    let link = &data["linkage"];
    let parent = &link["left_parent"];
    if data["schema_version"] != 2
        || digest(&data["base_config"]) != global["host_admission"]["config_sha256"]
        || data["live_admission_sha256"] != digest(global)
        || data["panel_sha256"] != boundary["panel_sha256"]
        || data["managed_cuda_bytes"] != boundary["evaluator_peak_cuda_bytes"]
        || link["evaluation_id"] != boundary["evaluation_id"]
        || link["gpu_ticket"] != global["ticket"]
        || link["campaign_id"] != global["context"]["campaign_id"]
        || parent["run_id"] != boundary["run_id"]
        || parent["generation"] != boundary["generation"]
        || parent["generation_sha256"] != boundary["generation_sha256"]
        || parent["inference_sha256"] != boundary["inference_sha256"]
        || data["originals"]["inference.json"]["sha256"] != boundary["inference_sha256"]
        || data["originals"]["inference.json"]["size"] != manifest.metadata()?.len()
        || data["originals"]["weights.pt"]["size"] != weights.metadata()?.len()
    {
        return Err(invalid(
            "live panel request identity differs from original grant",
        ));
    }
    let times = ["admission_bits", "execution_bits", "work_bits", "wall_bits"]
        .map(|key| bits(&data["live_deadlines"][key]));
    let [a, e, w, f] = times;
    let (a, e, w, f) = (a?, e?, w?, f?);
    if !(monotonic()? < a && a <= e && e <= w && w < f && f <= host_times[1]) {
        return Err(invalid(
            "live panel exceeds original host execution deadline",
        ));
    }
    let clock = CleanupClock::new(w, w, f)?;
    if nested_owner.is_some() {
        return Err(invalid("previous nested evaluator remains owned"));
    }
    // The nested reaper publishes its bounded observation independently of the
    // scorer output. Avoid a stdout pipe which could block the only reaper.
    let result_fd =
        unsafe { libc::memfd_create(c"gf-live-eval-retirement".as_ptr(), libc::MFD_CLOEXEC) };
    if result_fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let nested_reply = unsafe { File::from_raw_fd(result_fd) };
    let mut command = Command::new("/proc/self/exe");
    command
        .arg("--live-evaluation")
        .arg(python)
        .arg(std::process::id().to_string())
        .arg(format!("{:016x}", w.to_bits()))
        .arg(format!("{:016x}", f.to_bits()))
        .args(files.iter().map(|file| file.as_raw_fd().to_string()))
        .stdin(Stdio::null())
        .stdout(Stdio::from(nested_reply.try_clone()?));
    // Keep a single original auxiliary Child. The nested subreaper alone may
    // inspect adopted children while the training host remains live.
    inherit(&mut command, files.iter().map(AsRawFd::as_raw_fd).collect());
    let started = monotonic()?;
    *nested_owner = Some(command.spawn()?);
    let nested = nested_owner.as_mut().unwrap();
    let nested_pid = nested.id();
    let status = loop {
        if let Some(status) = nested.try_wait()? {
            break status;
        }
        if Instant::now() >= clock.finish {
            // Never kill the owner of the separate scorer process group.
            // The original supervisor keeps this Child until positive wait.
            return Err(invalid(
                "nested evaluator retirement unconfirmed at panel wall",
            ));
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    nested_owner.take();
    if !status.success() || monotonic()? >= f {
        return Err(invalid("nested evaluation did not positively retire"));
    }
    let nested_result = read_bounded(&nested_reply, MAX_REPLY)?;
    let retired: Value = serde_json::from_slice(&nested_result)
        .map_err(|_| invalid("invalid original nested evaluation retirement reply"))?;
    let output = read_bounded(reply, MAX_REPLY)?;
    let result: Value = output
        .strip_suffix(b"\n")
        .and_then(|body| body.rsplit(|b| *b == b'\n').next())
        .map(serde_json::from_slice)
        .transpose()
        .map_err(|_| invalid("invalid original evaluator settlement"))?
        .ok_or_else(|| invalid("original evaluator returned no settlement"))?;
    let succeeded = result["error"].is_null();
    if !output.ends_with(b"\n")
        || result["kind"] != "rust-player-live-evaluation-child-v2"
        || result["request_sha256"] != request_sha
        || result["pid"] != retired["origin"]["pid"]
        || result["cleanup_confirmed"] != true
        || retired["wait"]["exit_code"] != if succeeded { 0 } else { 1 }
    {
        return Err(invalid(
            "actual evaluator result lacks exact GPU settlement",
        ));
    }
    if succeeded {
        for key in ["manifest_sha256", "descriptor_sha256"] {
            hex(&result[key], 64)?;
        }
    } else if !result["manifest_sha256"].is_null() || !result["descriptor_sha256"].is_null() {
        return Err(invalid(
            "failed live scorer cannot publish a qualified panel",
        ));
    }
    Ok(
        json!({"schema_version":2,"kind":"rust-player-live-evaluation-retirement-v2",
        "boundary_sha256":digest(boundary),"global_admission_sha256":digest(global),
        "evaluator_supervisor_pid":nested_pid,"evaluator_retirement":retired,
        "reply_sha256":bytes_sha(&output),"result":result,"started_monotonic_bits":format!("{:016x}",started.to_bits()),
        "retired_monotonic_bits":format!("{:016x}",monotonic()?.to_bits())}),
    )
}

fn parse_arg<T: std::str::FromStr>(arg: &OsStr) -> Result<T> {
    arg.to_str()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| invalid("invalid live supervisor argument"))
}

fn parse_deadline(arg: &OsStr) -> Result<f64> {
    let value = arg
        .to_str()
        .ok_or_else(|| invalid("invalid live supervisor deadline encoding"))?;
    bits(&Value::String(value.to_owned()))
}

pub(crate) fn run_nested(args: &[OsString]) -> Result<()> {
    let [
        python,
        parent,
        work,
        wall,
        request,
        manifest,
        weights,
        reply,
    ] = args
    else {
        return Err(invalid("invalid live evaluation supervisor launch"));
    };
    if parse_arg::<i32>(parent)? != unsafe { libc::getppid() } {
        return Err(invalid("original live evaluator supervisor parent changed"));
    }
    let work = parse_deadline(work)?;
    let wall = parse_deadline(wall)?;
    // Preserve time for the Python worker's cooperative resource release and
    // reserve the rest of the original panel tail for forced group retirement.
    let clock = CleanupClock::new(work, work + (wall - work) / 2.0, wall)?;
    enable_subreaper()?;
    let [request, manifest, weights, reply] =
        [request, manifest, weights, reply].map(|arg| parse_arg::<RawFd>(arg));
    let (request, manifest, weights, reply) = (request?, manifest?, weights?, reply?);
    if [request, manifest, weights, reply].iter().any(|fd| *fd < 3) {
        return Err(invalid("private live evaluation descriptors required"));
    }
    let mut command = Command::new(python);
    command.args([
        "-I",
        "-m",
        "gf_cli.rust_player_eval_child",
        "--live",
        &manifest.to_string(),
        &weights.to_string(),
    ]);
    // SAFETY: inherited owned FDs belong exclusively to this nested process.
    command.stdin(unsafe { Stdio::from_raw_fd(request) });
    command.stdout(unsafe { Stdio::from_raw_fd(reply) });
    inherit(&mut command, vec![manifest, weights]);
    let mut evaluator = OwnedHost::spawn(&mut command, clock.finish)?;
    drop(command);
    let retired = evaluator.retire(clock)?;
    if !retired.descendants_reaped
        || !matches!(retired.wait.exit_code, Some(0 | 1))
        || retired
            .signals
            .iter()
            .any(|signal| signal.signal != libc::SIGTERM)
        || retired.wait.exit_code == Some(0) && !retired.signals.is_empty()
    {
        return Err(invalid("live evaluator did not settle cooperatively"));
    }
    println!(
        "{}",
        json!({"origin":retired.origin,"wait":retired.wait,
        "descendants":retired.descendants,"signals":retired.signals,
        "descendants_reaped":retired.descendants_reaped})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, os::fd::IntoRawFd, path::Path};

    #[test]
    fn nested_supervisor_accepts_exact_deadline_text_from_command_arguments() {
        let value = 123.125_f64;
        let argument = OsString::from(format!("{:016x}", value.to_bits()));
        assert_eq!(
            parse_deadline(&argument).unwrap().to_bits(),
            value.to_bits()
        );
        assert!(parse_deadline(OsStr::new("not-deadline-bits")).is_err());
    }

    #[test]
    fn nested_supervisor_reaps_the_actual_child_with_an_independent_group() {
        let _serial = crate::tests::PROCESS_TEST.lock().unwrap();
        let now = monotonic().unwrap();
        let files = [
            File::open("/dev/null").unwrap(),
            File::open("/dev/null").unwrap(),
            File::open("/dev/null").unwrap(),
            File::options().write(true).open("/dev/null").unwrap(),
        ];
        let mut args: Vec<OsString> = [
            "/bin/false".to_owned(),
            (unsafe { libc::getppid() }).to_string(),
            format!("{:016x}", (now + 0.5).to_bits()),
            format!("{:016x}", (now + 1.0).to_bits()),
        ]
        .map(OsString::from)
        .into();
        let [request, manifest, weights, reply] = files.map(IntoRawFd::into_raw_fd);
        args.extend([request, manifest, weights, reply].map(|fd| OsString::from(fd.to_string())));
        run_nested(&args).unwrap(); // Actual status 1 and positive Linux wait, no scorer result.
        unsafe {
            libc::close(manifest);
            libc::close(weights);
        }
    }

    fn run_nested_fault(mode: u8) {
        let _serial = crate::tests::PROCESS_TEST.lock().unwrap();
        let directory = std::env::temp_dir().join(format!(
            "rust-player-live-retirement-{}",
            crate::records::random_id().unwrap()
        ));
        fs::create_dir(&directory).unwrap();
        let source = directory.join("scorer.c");
        let binary = directory.join("scorer");
        fs::write(
            &source,
            r#"
#include <signal.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

int main(void) {
    char mode;
    if (read(STDIN_FILENO, &mode, 1) != 1) return 10;
    sigset_t blocked;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGTERM);
    if (sigprocmask(SIG_BLOCK, &blocked, NULL) != 0) return 11;
    alarm(4);
    if (mode == 'L') {
        pid_t child = fork();
        if (child < 0) return 12;
        if (child > 0) {
            dprintf(STDOUT_FILENO, "scorer %d\ndescendant %d\n", getpid(), child);
            return 0;
        }
        alarm(4);
    } else {
        dprintf(STDOUT_FILENO, "scorer %d\n", getpid());
    }
    int signal;
    struct timespec received;
    if (sigwait(&blocked, &signal) != 0 || clock_gettime(CLOCK_MONOTONIC, &received) != 0)
        return 13;
    dprintf(STDOUT_FILENO, "term %lld.%09ld\n", (long long)received.tv_sec, received.tv_nsec);
    if (mode == 'L') return 0;
    for (;;) pause();
}
"#,
        )
        .unwrap();
        assert!(
            Command::new("cc")
                .arg(&source)
                .arg("-o")
                .arg(&binary)
                .status()
                .unwrap()
                .success()
        );
        let request = directory.join("request");
        fs::write(&request, [mode]).unwrap();
        let reply = directory.join("reply");
        let manifest = File::open("/dev/null").unwrap();
        let weights = File::open("/dev/null").unwrap();
        let fds = [
            File::open(request).unwrap().into_raw_fd(),
            manifest.as_raw_fd(),
            weights.as_raw_fd(),
            File::create(&reply).unwrap().into_raw_fd(),
        ];
        let now = monotonic().unwrap();
        let work = now + 0.25;
        let wall = now + 1.75;
        let mut args = vec![
            binary.into_os_string(),
            OsString::from(unsafe { libc::getppid() }.to_string()),
            OsString::from(format!("{:016x}", work.to_bits())),
            OsString::from(format!("{:016x}", wall.to_bits())),
        ];
        args.extend(fds.map(|fd| OsString::from(fd.to_string())));
        let result = run_nested(&args);
        let retired = monotonic().unwrap();
        let facts = fs::read_to_string(reply).unwrap();
        fs::remove_dir_all(directory).unwrap();
        let evidence = |key: &str| {
            facts
                .lines()
                .find_map(|line| {
                    let (kind, value) = line.split_once(' ')?;
                    (kind == key).then_some(value)
                })
                .unwrap_or_else(|| panic!("missing {key} in {facts:?}"))
        };
        let assert_reaped = |pid: i32| {
            let waited = unsafe { libc::waitpid(pid, std::ptr::null_mut(), libc::WNOHANG) };
            assert_eq!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(libc::ECHILD)
            );
            assert_eq!(waited, -1);
            assert!(!Path::new("/proc").join(pid.to_string()).exists());
        };
        assert_eq!(
            result.unwrap_err().to_string(),
            "live evaluator did not settle cooperatively"
        );
        assert_reaped(evidence("scorer").parse().unwrap());
        let term: f64 = evidence("term").parse().unwrap();
        assert!(work <= term && term <= retired && retired < wall);
        if mode == b'L' {
            assert_reaped(evidence("descendant").parse().unwrap());
        } else {
            assert!(retired >= work + (wall - work) / 2.0);
        }
    }

    #[test]
    fn nested_supervisor_rejects_a_successful_scorer_with_a_leftover_descendant() {
        run_nested_fault(b'L');
    }

    #[test]
    fn nested_supervisor_reaps_a_stubborn_scorer_in_the_recovery_window() {
        run_nested_fault(b'S');
    }

    #[test]
    fn parked_grant_charges_both_live_cuda_owners_and_exact_invocation() {
        // This request fixture uses Python's canonical JSON and uuid.UUID text.
        let fixture: Value = serde_json::from_slice(include_bytes!(
            "../../../tests/fixtures/hpo_live_evaluation_boundary_v2.json"
        ))
        .unwrap();
        let admission = &fixture["admission"];
        let operation = text(&fixture["operation"]).unwrap();
        let mut boundary = fixture["boundary"].clone();
        validate_boundary(&boundary, admission, operation).unwrap();
        boundary["evaluator_peak_cuda_bytes"] = json!(301);
        assert!(validate_boundary(&boundary, admission, operation).is_err());
        boundary["evaluator_peak_cuda_bytes"] = json!(300);
        boundary["invocation_id"] = json!("another");
        assert!(validate_boundary(&boundary, admission, operation).is_err());
        boundary["invocation_id"] = json!("invocation");
        boundary["generation"] = json!(2);
        assert!(validate_boundary(&boundary, admission, operation).is_err());
    }

    #[test]
    fn live_descriptor_inheritance_keeps_only_explicit_readonly_owners() {
        let _serial = crate::tests::PROCESS_TEST.lock().unwrap();
        let owned = File::open("/dev/null").unwrap();
        let foreign = File::open("/dev/null").unwrap();
        // Model an inherited legacy launch FD with FD_CLOEXEC initially clear.
        let fd = foreign.as_raw_fd();
        assert_eq!(unsafe { libc::fcntl(fd, libc::F_SETFD, 0) }, 0);
        let mut child = Command::new("/bin/sh");
        child
            .args([
                "-c",
                "test -e /proc/self/fd/$1 && test ! -e /proc/self/fd/$2",
                "check",
            ])
            .arg(owned.as_raw_fd().to_string())
            .arg(fd.to_string());
        inherit(&mut child, vec![owned.as_raw_fd()]);
        assert!(child.status().unwrap().success());
    }
}
