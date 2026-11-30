//! Shared TestServer management, scoped to one already admitted Native actor.
use super::{Http, ensure, error, wait_duration};
use crate::{
    error::{Error, Result},
    json::{Value, ValueExt},
    structured_controls::checksum,
};
use reqwest::{
    Method, StatusCode,
    header::{AUTHORIZATION, HeaderValue},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    fs::OpenOptions,
    io::Read,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    time::Duration,
};

pub(super) const INFO_PATH: &str = "/debug/v1/test-server/shared/info";
const INSTANCE_HEADER: &str = "x-gf-test-server-instance";

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SharedBinding {
    pub(super) slot_id: String,
    pub(super) token_path: PathBuf,
}

pub(super) fn validate_info(value: &Value, effective: &Value) -> Result<()> {
    value.closed(
        &[
            "schema_version",
            "server_instance_id",
            "plan_digest",
            "slot_count",
            "max_active_games",
            "effective_config",
        ],
        &[],
    )?;
    checksum(&value["plan_digest"])?;
    let instance = value["server_instance_id"].string()?;
    ensure(
        instance.len() == 36
            && instance.bytes().enumerate().all(|(i, b)| match i {
                8 | 13 | 18 | 23 => b == b'-',
                14 => b == b'4',
                19 => b"89ab".contains(&b),
                _ => lower_hex(b),
            })
            && value["schema_version"].as_u64() == Some(1)
            && value["max_active_games"].as_u64().is_some_and(|active| {
                active > 0
                    && value["slot_count"]
                        .as_u64()
                        .is_some_and(|count| active <= count)
            })
            && effective.is_object()
            && &value["effective_config"] == effective,
        "invalid shared TestServer attestation",
    )
}

impl SharedBinding {
    pub(super) fn validate(&self, episode: &str, fingerprint: &str) -> Result<()> {
        ensure(
            self.slot_id == episode
                && (1..=64).contains(&self.slot_id.len())
                && self
                    .slot_id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                && self.token_path.is_absolute()
                && fingerprint
                    .strip_prefix("v1-")
                    .is_some_and(|digest| digest.len() == 64 && digest.bytes().all(lower_hex)),
            "invalid shared TestServer slot binding",
        )
    }
}

fn lower_hex(b: u8) -> bool {
    b.is_ascii_digit() || (b'a'..=b'f').contains(&b)
}

pub(super) fn read_authorization(path: &Path) -> Result<HeaderValue> {
    let failure = || error("invalid private shared TestServer management token file");
    let token_file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(|_| failure())?;
    let metadata = token_file.metadata().map_err(|_| failure())?;
    if !metadata.is_file() || metadata.mode() & 0o077 != 0 {
        return Err(failure());
    }
    let mut bytes = Vec::with_capacity(66);
    token_file
        .take(66)
        .read_to_end(&mut bytes)
        .map_err(|_| failure())?;
    let token = bytes.strip_suffix(b"\n").unwrap_or(&bytes);
    if token.len() != 64 || !token.iter().copied().all(lower_hex) {
        return Err(failure());
    }
    let mut bearer = [0; 71];
    bearer[..7].copy_from_slice(b"Bearer ");
    bearer[7..].copy_from_slice(token);
    let mut value = HeaderValue::from_bytes(&bearer).map_err(|_| failure())?;
    value.set_sensitive(true);
    Ok(value)
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct SharedSlotReceipt {
    slot_id: String,
    state: &'static str,
    pub(crate) game_id: String,
}

pub(crate) fn validate_committed_slot(value: &Value, slot: &str, game: &str) -> Result<()> {
    value.closed(&["slot_id", "state", "game_id"], &[])?;
    ensure(
        value["slot_id"] == slot
            && value["state"] == "created"
            && value["game_id"] == game
            && game.len() == 26
            && matches!(game.as_bytes()[0], b'0'..=b'7')
            && game
                .bytes()
                .all(|b| b"0123456789ABCDEFGHJKMNPQRSTVWXYZ".contains(&b)),
        "invalid shared TestServer Create receipt binding",
    )
}

enum SlotResult {
    Created(SharedSlotReceipt),
    Wait,
    RetryFailure,
}

fn slot_result(status: StatusCode, value: Value, slot: &str) -> Result<SlotResult> {
    match status {
        StatusCode::OK | StatusCode::CREATED => {
            let game = value["game_id"].string()?;
            validate_committed_slot(&value, slot, game)?;
            Ok(SlotResult::Created(SharedSlotReceipt {
                slot_id: slot.to_owned(),
                state: "created",
                game_id: game.to_owned(),
            }))
        }
        StatusCode::ACCEPTED => {
            value.closed(&["slot_id", "state", "game_id"], &[])?;
            ensure(
                value["slot_id"] == slot
                    && value["state"] == "creating"
                    && value["game_id"].is_null(),
                "invalid shared TestServer in-progress receipt",
            )?;
            Ok(SlotResult::Wait)
        }
        StatusCode::SERVICE_UNAVAILABLE => {
            value.closed(&["error"], &[])?;
            let detail = value.require("error")?;
            detail.closed(&["code", "message", "details"], &[])?;
            match detail["code"].as_str() {
                Some("CAPACITY_EXCEEDED") => Ok(SlotResult::Wait),
                Some("CREATE_PERSISTENCE_FAILED") => Ok(SlotResult::RetryFailure),
                Some("ADMISSION_CLOSED") => Err(error("shared TestServer admission closed")),
                _ => Err(error("unexpected shared TestServer service error")),
            }
        }
        _ => Err(error(format!(
            "shared TestServer Create rejected (HTTP {})",
            status.as_u16()
        ))),
    }
}

impl Http {
    pub(super) async fn management(
        &mut self,
        method: Method,
        path: &str,
        payload: Option<&[u8]>,
    ) -> Result<(StatusCode, Value)> {
        if crate::budget::monotonic() >= self.deadline {
            return Err(Error::Deadline);
        }
        let authorization = self
            .shared_authorization
            .as_ref()
            .ok_or_else(|| error("missing shared TestServer authorization"))?;
        let mut request = self
            .wire_request(method.clone(), path, payload)
            .header(AUTHORIZATION, authorization.clone());
        if method == Method::PUT {
            let instance = self.server.startup_info["server_instance_id"].string()?;
            request = request.header(INSTANCE_HEADER, instance);
        }
        let response = self
            .send(request)
            .await
            .map_err(|_| Error::Io("shared TestServer management delivery unknown".into()))?;
        ensure(
            super::no_store(&response),
            "shared TestServer management response requires no-store",
        )?;
        let status = response.status();
        let bytes = response.bytes().await.map_err(|_| {
            self.facts.transport_errors += 1;
            Error::Io("shared TestServer management response body unavailable".into())
        })?;
        let value = if status.is_success()
            && let Some(control) = self.eligible_response_control()?
        {
            super::decode_response_body(&bytes, Some(&control))?
        } else {
            serde_json::from_slice(&bytes)
                .map_err(|_| error("invalid shared TestServer management response JSON"))?
        };
        Ok((status, value))
    }

    pub(super) async fn create_shared(&mut self) -> Result<SharedSlotReceipt> {
        let slot = self
            .server
            .shared
            .as_ref()
            .expect("shared Create has a validated slot")
            .slot_id
            .clone();
        let path = format!("/debug/v1/test-server/shared/slots/{slot}");
        let payload =
            serde_json::to_vec(&json!({"seed_fingerprint":self.server.expected_fingerprint}))
                .map_err(|_| error("invalid shared TestServer Create payload"))?;
        let mut failures = 0;
        let mut delay = Duration::from_millis(20);
        loop {
            let reply = if self.reconnect {
                match self.attest_inner().await {
                    Ok(()) => self.management(Method::PUT, &path, Some(&payload)).await,
                    Err(failure @ Error::Io(_)) => Err(failure),
                    Err(failure) => {
                        self.poisoned = true;
                        return Err(failure);
                    }
                }
            } else {
                self.management(Method::PUT, &path, Some(&payload)).await
            };
            match reply {
                Ok((status, value)) => match slot_result(status, value, &slot)? {
                    SlotResult::Created(receipt) => return Ok(receipt),
                    SlotResult::Wait => {}
                    SlotResult::RetryFailure => {
                        failures += 1;
                        ensure(
                            failures <= 2,
                            "shared TestServer Create persistence retry exhausted",
                        )?;
                    }
                },
                Err(failure @ Error::Io(_)) => {
                    self.reconnect = true;
                    failures += 1;
                    if failures > 2 {
                        return Err(failure);
                    }
                }
                Err(failure) => return Err(failure),
            }
            let remaining = wait_duration(self.deadline)?;
            if remaining.is_zero() {
                return Err(Error::Deadline);
            }
            // Pending/capacity retries retain the same lease and original deadline.
            tokio::time::sleep(delay.min(remaining)).await;
            delay = (delay * 2).min(Duration::from_millis(250));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::StatusCode;
    use serde_json::json;

    const SLOT: &str = "p0-seat0";
    const GAME: &str = "01KB6B9PNA70M4YVRDX5JF823P";

    #[test]
    fn shared_slot_reply_requires_the_same_slot_and_a_canonical_game_id() {
        for status in [StatusCode::OK, StatusCode::CREATED] {
            let value = json!({"slot_id":SLOT,"state":"created","game_id":GAME});
            let SlotResult::Created(receipt) = slot_result(status, value.clone(), SLOT).unwrap()
            else {
                panic!("valid acknowledgement must bind a game");
            };
            assert_eq!(serde_json::to_value(receipt).unwrap(), value);
            for invalid in [
                json!({"slot_id":"other","state":"created","game_id":GAME}),
                json!({"slot_id":SLOT,"state":"creating","game_id":null}),
                json!({"slot_id":SLOT,"state":"created","game_id":GAME.to_lowercase()}),
                json!({"slot_id":SLOT,"state":"created","game_id":format!("8{}", &GAME[1..])}),
                json!({"slot_id":SLOT,"state":"created","game_id":GAME,"extra":1}),
            ] {
                assert!(slot_result(status, invalid, SLOT).is_err());
            }
        }
    }

    #[test]
    fn only_the_typed_same_slot_retry_states_are_retriable() {
        let pending = json!({"slot_id":SLOT,"state":"creating","game_id":null});
        assert!(matches!(
            slot_result(StatusCode::ACCEPTED, pending, SLOT).unwrap(),
            SlotResult::Wait
        ));
        for invalid in [
            json!({"slot_id":SLOT,"state":"creating"}),
            json!({"slot_id":SLOT,"state":"created","game_id":GAME}),
            json!({"slot_id":"other","state":"creating","game_id":null}),
        ] {
            assert!(slot_result(StatusCode::ACCEPTED, invalid, SLOT).is_err());
        }
        let envelope =
            |code| json!({"error":{"code":code,"message":"private test sentinel","details":{}}});
        assert!(matches!(
            slot_result(
                StatusCode::SERVICE_UNAVAILABLE,
                envelope("CAPACITY_EXCEEDED"),
                SLOT
            )
            .unwrap(),
            SlotResult::Wait
        ));
        assert!(matches!(
            slot_result(
                StatusCode::SERVICE_UNAVAILABLE,
                envelope("CREATE_PERSISTENCE_FAILED"),
                SLOT
            )
            .unwrap(),
            SlotResult::RetryFailure
        ));
        for (status, code) in [
            (StatusCode::SERVICE_UNAVAILABLE, "ADMISSION_CLOSED"),
            (StatusCode::CONFLICT, "SLOT_SEED_MISMATCH"),
            (StatusCode::CONFLICT, "INSTANCE_MISMATCH"),
            (StatusCode::UNAUTHORIZED, "UNAUTHORIZED"),
        ] {
            let e = slot_result(status, envelope(code), SLOT).err().unwrap();
            assert!(!e.to_string().contains("private test sentinel"));
        }
    }
}
