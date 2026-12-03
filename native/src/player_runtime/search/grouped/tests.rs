use super::*;
use crate::structured_journal::card_instance::GROUPED_GENERATOR;

fn discard_fixture() -> (Input, Config, Costs) {
    let originals: Value = serde_json::from_slice(include_bytes!(
        "../../../../../tests/fixtures/rust_player_v5/originals.json"
    ))
    .unwrap();
    let episode = &originals["episodes"][3];
    let mut config = Config::parse(&episode["actions"], &episode["rules"]).unwrap();
    let mut input = Input::parse(
        &episode["decisions"][0]["frame"],
        &json!([]),
        &config,
        &Budget::new(12usize << 30),
        &Control::new(f64::MAX).unwrap(),
    )
    .unwrap();
    config.generator = GROUPED_GENERATOR.into();
    config.max_sequence_length = 4;
    config.max_candidates = 16;
    config.max_temporary_candidates = 16;
    config.count_states = 10000;
    config.max_expansions = 10000;
    input.choice = "turn_action".into();
    input.cards = (0..5)
        .map(|slot| rules::Card {
            slot,
            miracle: false,
            hand: true,
            id: "leather-clothes".into(),
            kind: if slot == 2 { "weapons" } else { "armor" }.into(),
            ability: String::new(),
            subclass: String::new(),
            roles: vec![],
            cost: 0,
            attack: 0,
            defense: 1,
            price: 1,
            ability_value: 0,
            attribute: "neutral".into(),
        })
        .collect();
    input.usable = vec![false; 5];
    input.end_times = false;
    input.can_pray = true;
    input.can_discard = true;
    input.trade = Default::default();
    input.phenomena.clear();
    (
        input,
        config,
        Costs::parse(&episode["numeric_costs"]).unwrap(),
    )
}

fn run(input: &Input, config: &Config, costs: &Costs) -> (Vec<Proposal>, SearchEvidence) {
    let mut rng = PythonRng::seed(17);
    run_with_clock(input, config, costs, vec![0.; 20000], &mut rng)
}

fn run_with_clock(
    input: &Input,
    config: &Config,
    costs: &Costs,
    values: Vec<f64>,
    rng: &mut PythonRng,
) -> (Vec<Proposal>, SearchEvidence) {
    let mut clock = Clock::parse(&json!(values)).unwrap();
    let (columns, evidence) = generate_columns(input, config, costs, rng, &mut clock).unwrap();
    let SearchColumns::Persisted(table) = columns else {
        panic!("fixture must exercise the persisted search");
    };
    (table.proposals(), evidence)
}

#[test]
fn discard_counts_exact_subsets_without_invalid_order_work() {
    let (input, config, costs) = discard_fixture();
    let (rows, evidence) = run(&input, &config, &costs);
    let actual: HashSet<Vec<usize>> = rows
        .into_iter()
        .filter(|p| p.kind == "discard")
        .map(|p| p.refs)
        .collect();
    let expected = [
        vec![0],
        vec![1],
        vec![3],
        vec![4],
        vec![0, 1],
        vec![0, 3],
        vec![0, 4],
        vec![1, 3],
        vec![1, 4],
        vec![3, 4],
        vec![0, 1, 3],
        vec![0, 1, 4],
        vec![0, 3, 4],
        vec![1, 3, 4],
        vec![0, 1, 3, 4],
    ];
    assert_eq!(actual, HashSet::from(expected));
    assert_eq!(evidence.prunes, 0);
    assert_eq!(evidence.attempts, 16);
    assert_eq!(evidence.precount.mode, "exact");
    assert_eq!(evidence.precount.totals.complete, 16);
    assert_eq!(evidence.precount.totals.elements, 32);
    assert_eq!(evidence.precount.totals.attempts, 16);
    assert!(evidence.precount.full_enumeration_admitted);
    assert!(evidence.complete);
    assert!(evidence.reasons.is_empty());
}

#[test]
fn discard_stops_on_first_distinct_row_over_either_cap() {
    for (maximum, temporary, reason) in [
        (13, 15, "max_candidates"),
        (15, 13, "max_temporary_candidates"),
    ] {
        let (input, mut config, costs) = discard_fixture();
        config.max_candidates = maximum;
        config.max_temporary_candidates = temporary;
        let (rows, evidence) = run(&input, &config, &costs);
        assert_eq!(rows.len(), 13);
        assert_eq!(evidence.discovered, 13);
        assert_eq!(evidence.attempts, 14);
        assert_eq!(evidence.mandatory, 5);
        assert_eq!(evidence.reasons, [reason]);
        assert!(!evidence.complete);
    }
}

#[test]
fn count_limits_keep_a_conservative_bound_and_leave_discard_discovery_unchanged() {
    let (input, mut config, costs) = discard_fixture();
    config.count_states = 1;
    config.count_milliseconds = 50;
    let (_, capped) = run(&input, &config, &costs);
    assert_eq!(capped.precount.count_states, 1);
    assert_eq!(capped.precount.mode, "upper_bound");
    assert_eq!(capped.precount.totals.complete, 16);
    assert_eq!(capped.reasons, ["count_states"]);
    assert!(capped.complete);

    config.count_states = 10000;
    let mut clock = vec![0.051; 20000];
    clock[..3].fill(0.);
    let (_, timed) = run_with_clock(&input, &config, &costs, clock, &mut PythonRng::seed(17));
    assert_eq!(timed.precount.count_states, 1);
    assert_eq!(timed.precount.mode, "upper_bound");
    assert_eq!(timed.precount.totals.complete, 16);
    assert_eq!(timed.reasons, ["count_time"]);
    assert!(timed.complete);
    assert_eq!(capped.rng_after, timed.rng_after);
}

#[test]
fn sacrifice_interleaves_lengths_and_repeats_fixed_seed_output() {
    let (mut input, mut config, costs) = discard_fixture();
    input.end_times = true;
    input.can_sacrifice = true;
    config.max_candidates = 8;
    let (rows, first) = run(&input, &config, &costs);
    let (replay, second) = run(&input, &config, &costs);
    assert_eq!(rows, replay);
    assert_eq!(first.rng_after, second.rng_after);
    assert_eq!(first.attempts, second.attempts);
    let mut lengths: Vec<_> = rows
        .into_iter()
        .filter(|p| p.kind == "sacrifice")
        .map(|p| p.refs.len())
        .collect();
    lengths.sort_unstable();
    assert_eq!(lengths, [1, 1, 1, 1, 2, 3, 4]);
    assert_eq!(first.reasons, ["max_candidates"]);
}

#[test]
fn duplicate_exchange_attempts_do_not_turn_exact_capacity_into_a_cutoff() {
    let (mut input, mut config, costs) = discard_fixture();
    input.can_pray = false;
    input.can_discard = false;
    input.trade[0] = vec![0];
    (input.hp, input.mp, input.money) = (0, 0, 0);
    config.max_candidates = 1;
    config.max_temporary_candidates = 1;
    let (rows, evidence) = run(&input, &config, &costs);
    assert_eq!(rows, [Proposal::exchange(0, [0, 0, 0])]);
    assert_eq!(evidence.precount.mode, "exact");
    assert_eq!(evidence.precount.totals.complete, 1);
    assert_eq!(evidence.precount.totals.attempts, 5);
    assert_eq!(evidence.attempts, 5);
    assert_eq!(evidence.prunes, 4);
    assert!(evidence.complete);
    assert!(evidence.reasons.is_empty());
}

#[test]
fn a_cap_cannot_remove_a_mandatory_candidate() {
    let (input, mut config, costs) = discard_fixture();
    config.max_candidates = 4;
    let mut rng = PythonRng::seed(17);
    let mut clock = Clock::parse(&json!(vec![0.; 100])).unwrap();
    let outcome = generate_columns(&input, &config, &costs, &mut rng, &mut clock);
    assert_eq!(
        outcome.err(),
        Some(error("mandatory coverage cannot fit max_candidates"))
    );
}

fn perceived_card(
    slot: usize,
    id: &str,
    kind: &str,
    ability: &str,
    subclass: &str,
    roles: &[&str],
) -> rules::Card {
    rules::Card::new(
        slot,
        &json!({"kind": if subclass.is_empty() { "artifact" } else { "miracle" }}),
        &json!({
            "definition_id": id, "kind": kind, "ability": ability, "mp_cost": 3,
            "attack": 4, "defense": if kind == "armor" { 3 } else { 0 },
            "attribute": "fire",
            "classification": { "miracle_subclass": subclass, "use_roles": roles }
        }),
    )
}

fn compare_complete_ordered(input: &Input, config: &Config, costs: &Costs) -> HashSet<Proposal> {
    let (rows, grouped) = run(input, config, costs);
    let (replay, replayed) = run(input, config, costs);
    assert_eq!(rows, replay);
    assert_eq!(grouped.rng_after, replayed.rng_after);
    assert!(grouped.complete);
    assert_eq!(grouped.precount.mode, "upper_bound");

    let mut v5 = config.clone();
    v5.generator = "public-card-instance-diverse-v5".into();
    let (reference, legacy) = run(input, &v5, costs);
    assert!(legacy.complete);
    assert!(grouped.attempts < legacy.attempts);
    let proposals: HashSet<_> = rows.into_iter().collect();
    assert_eq!(proposals, HashSet::from_iter(reference));

    // Counts for ordered families are deliberately conservative.
    assert!(grouped.precount.totals.complete >= proposals.len() as u64);
    assert!(grouped.precount.totals.attempts >= grouped.attempts);
    proposals
}

#[test]
fn turn_join_preserves_wand_aura_mirage_and_adjacent_cost_cut_orders() {
    let (mut input, mut config, costs) = discard_fixture();
    input.targets = vec!["opponent".into(), "self".into()];
    input.mp = 9;
    input.can_discard = false;
    input.cards = vec![
        perceived_card(0, "wooden-sword", "weapons", "", "", &["weapon"]),
        perceived_card(
            1,
            "fire-wand",
            "weapons",
            "setElement",
            "",
            &["additional_attack"],
        ),
        perceived_card(
            2,
            "aura",
            "miracles",
            "doubleAtk",
            "attack_support",
            &["additional_attack"],
        ),
        perceived_card(
            3,
            "mirage",
            "miracles",
            "attackEveryEnemy",
            "attack_support",
            &["additional_attack"],
        ),
        perceived_card(4, "spiritual-staff", "weapons", "cutCost", "", &["weapon"]),
        perceived_card(5, "fireball", "miracles", "", "weapon", &["weapon"]),
        perceived_card(6, "fireball", "miracles", "", "weapon", &["weapon"]),
        perceived_card(7, "wind", "miracles", "", "status", &["status"]),
    ];
    input.usable = vec![true; input.cards.len()];
    config.max_candidates = 1024;
    config.max_temporary_candidates = 1024;

    let rows = compare_complete_ordered(&input, &config, &costs);
    let play = |r: &[usize]| Proposal::new("play_sequence", "opponent", r.to_vec());
    for refs in [
        &[0, 2, 1, 3][..],
        &[0, 1, 2, 3],
        &[1, 2, 4],
        &[5, 6],
        &[6, 5],
        &[5, 4, 6],
        &[7, 4],
        &[4],
    ] {
        assert!(rows.contains(&play(refs)), "missing {refs:?}");
    }
    for refs in [&[2, 0][..], &[5, 1], &[0, 4], &[7, 1]] {
        assert!(!rows.contains(&play(refs)), "extra {refs:?}");
    }
}

#[test]
fn v7_keeps_primary_miracles_before_additional_attack_boundaries() {
    let (mut input, mut config, costs) = discard_fixture();
    input.targets = vec!["opponent".into()];
    input.mp = 24;
    input.can_discard = false;
    input.cards = vec![
        perceived_card(0, "thunder", "miracles", "", "weapon", &["weapon"]),
        perceived_card(
            1,
            "fireball",
            "miracles",
            "",
            "additional_weapon",
            &["additional_attack"],
        ),
        perceived_card(2, "thunder", "miracles", "", "weapon", &["weapon"]),
        perceived_card(
            3,
            "aura",
            "miracles",
            "doubleAtk",
            "attack_support",
            &["additional_attack"],
        ),
        perceived_card(
            4,
            "mirage",
            "miracles",
            "attackEveryEnemy",
            "attack_support",
            &["additional_attack"],
        ),
        perceived_card(5, "spiritual-staff", "weapons", "cutCost", "", &["weapon"]),
    ];
    input.cards[3].attack = 0;
    input.cards[4].attack = 0;
    input.usable = vec![true; input.cards.len()];
    config.max_candidates = 512;
    config.max_temporary_candidates = 512;

    let (legacy, v6) = run(&input, &config, &costs);
    config.generator = GROUPED_GENERATOR_V7.into();
    let (rows, v7) = run(&input, &config, &costs);
    assert!(v6.complete && v7.complete);

    let play = |refs: &[usize]| Proposal::new("play_sequence", "opponent", refs.to_vec());
    for refs in [&[0, 1, 2][..], &[0, 3, 2], &[0, 1, 5, 2]] {
        assert!(
            legacy.contains(&play(refs)),
            "missing legacy fixture {refs:?}"
        );
        assert!(!rows.contains(&play(refs)), "illegal v7 order {refs:?}");
    }
    for refs in [
        &[0, 2, 1][..],
        &[2, 0, 1],
        &[0, 2, 3],
        &[0, 4, 2],
        &[0, 1, 5],
        &[0, 5, 2, 1],
    ] {
        assert!(rows.contains(&play(refs)), "missing v7 order {refs:?}");
    }
    let follows_boundary = |refs: &[usize]| {
        let mut has_boundary = false;
        for &slot in refs {
            if has_boundary && matches!(slot, 0 | 2) {
                return true;
            }
            has_boundary |= matches!(slot, 1 | 3);
        }
        false
    };
    let expected: HashSet<_> = legacy
        .into_iter()
        .filter(|row| row.kind != "play_sequence" || !follows_boundary(&row.refs))
        .collect();
    assert_eq!(rows, run(&input, &config, &costs).0);
    assert_eq!(HashSet::from_iter(rows), expected);
    assert!(v7.attempts < v6.attempts);
}

#[test]
fn defense_join_preserves_rainbow_priority_and_ambiguous_hybrid_evidence() {
    let (mut input, mut config, costs) = discard_fixture();
    input.choice = "defense".into();
    input.can_allow = true;
    input.context = rules::Incoming::Unknown;
    input.defense_direct = Some(0b11101);
    input.mp = 1;
    input.cards = vec![
        perceived_card(
            0,
            "rainbow-curtain",
            "armor",
            "filterAtkElement",
            "",
            &["numeric_defense"],
        ),
        perceived_card(
            1,
            "spiritual-sash",
            "armor",
            "cutCost",
            "",
            &["numeric_defense"],
        ),
        perceived_card(
            2,
            "mystical-armor",
            "armor",
            "reflectMiracle",
            "",
            &["numeric_defense"],
        ),
        perceived_card(3, "disorder", "miracles", "bounceMiracle", "defense", &[]),
        perceived_card(4, "leather-clothes", "armor", "", "", &["numeric_defense"]),
    ];
    input.usable = vec![true; input.cards.len()];
    config.max_candidates = 128;
    config.max_temporary_candidates = 128;

    let rows = compare_complete_ordered(&input, &config, &costs);
    let respond = |r: &[usize]| Proposal::new("respond", "omitted", r.to_vec());
    for refs in [&[0, 1, 4][..], &[0, 4, 1], &[3, 1], &[2]] {
        assert!(rows.contains(&respond(refs)), "missing {refs:?}");
    }
    for refs in [&[1][..], &[4, 0, 1], &[2, 4], &[4, 2], &[3, 1, 4]] {
        assert!(!rows.contains(&respond(refs)), "extra {refs:?}");
    }
}

#[test]
fn v7_caps_ordinary_discard_but_not_sacrifice_or_v6() {
    let (mut input, mut config, costs) = discard_fixture();
    input.cards = (0..7)
        .map(|slot| {
            perceived_card(
                slot,
                "leather-clothes",
                "armor",
                "",
                "",
                &["numeric_defense"],
            )
        })
        .collect();
    input.usable = vec![false; 7];
    input.can_sacrifice = true;
    config.max_sequence_length = 7;
    config.max_candidates = 128;
    config.max_temporary_candidates = 128;

    let (legacy, evidence) = run(&input, &config, &costs);
    assert_eq!(evidence.precount.totals.complete, 128);
    assert!(
        legacy
            .iter()
            .any(|row| row.kind == "discard" && row.refs.len() == 7)
    );

    config.generator = GROUPED_GENERATOR_V7.into();
    let (capped, evidence) = run(&input, &config, &costs);
    assert!(evidence.complete);
    assert_eq!(evidence.precount.mode, "exact");
    assert_eq!(evidence.precount.totals.complete, 120);
    assert_eq!(
        HashSet::from_iter(capped),
        legacy
            .into_iter()
            .filter(|row| row.refs.len() <= 5)
            .collect::<HashSet<_>>()
    );

    config.max_sequence_length = 3;
    let (short, evidence) = run(&input, &config, &costs);
    assert!(evidence.complete);
    assert_eq!(evidence.precount.totals.complete, 64);
    assert!(short.iter().all(|row| row.refs.len() <= 3));

    config.max_sequence_length = 7;
    input.end_times = true;
    input.can_pray = false;
    let (sacrifices, evidence) = run(&input, &config, &costs);
    assert!(evidence.complete);
    assert_eq!(evidence.precount.totals.complete, 127);
    assert!(
        sacrifices
            .iter()
            .any(|row| row.kind == "sacrifice" && row.refs.len() == 7)
    );
}

fn defense_fixture() -> (Input, Config, Costs) {
    let (mut input, mut config, costs) = discard_fixture();
    input.choice = "defense".into();
    input.can_allow = true;
    input.context = rules::Incoming::Weapon;
    input.defense_direct = Some(0b1111);
    input.flash = false;
    input.mp = 20;
    input.cards = [
        "leather-clothes",
        "leather-clothes",
        "leather-clothes",
        "wooden-shield",
    ]
    .into_iter()
    .enumerate()
    .map(|(slot, id)| perceived_card(slot, id, "armor", "", "", &["numeric_defense"]))
    .collect();
    input.usable = vec![true; 4];
    config.max_candidates = 128;
    config.max_temporary_candidates = 128;
    (input, config, costs)
}

#[test]
fn v7_prunes_only_adjacent_descending_passive_defenses() {
    let (input, mut config, costs) = defense_fixture();
    let (old, v6) = run(&input, &config, &costs);
    config.generator = GROUPED_GENERATOR_V7.into();

    let (new, v7) = run(&input, &config, &costs);
    assert!(v6.complete && v7.complete);
    assert!(v7.attempts < v6.attempts);
    let eligible = |pair: &[usize]| pair[0] < 3 && pair[1] < 3 && pair[0] > pair[1];
    assert_eq!(
        HashSet::from_iter(new),
        old.into_iter()
            .filter(|row| !row.refs.windows(2).any(eligible))
            .collect::<HashSet<_>>(),
    );
}

#[test]
#[cfg(target_pointer_width = "64")]
fn v6_defense_keeps_its_prefix_budget_at_the_numeric_limit() {
    let (mut input, config, mut costs) = defense_fixture();
    input.cards.truncate(2);
    input.usable.truncate(2);
    let v6_capacity = 51;
    costs.max_preparation_bytes = costs
        .estimate(3, 2, 4, 3, 2, v6_capacity)
        .unwrap()
        .preparation;

    let (rows, evidence) = run(&input, &config, &costs);
    assert_eq!(rows.len(), 3);
    assert_eq!(evidence.reasons, ["numeric_costs"]);
    assert_eq!(
        evidence.precount.preparation_bytes,
        costs
            .estimate(5, 6, 4, 5, 6, v6_capacity)
            .unwrap()
            .preparation,
    );
}

#[test]
fn v7_preserves_uncertain_or_effectful_defense_orders() {
    let (input, mut config, costs) = defense_fixture();
    let descending = Proposal::new("respond", "omitted", vec![1, 0]);

    let mut dream = input.clone();
    dream.awake = false;
    let mut flash = input.clone();
    flash.flash = true;
    let mut different_direct_membership = input.clone();
    different_direct_membership.defense_direct = Some(0b1101);
    let mut cost_cut = input.clone();
    for card in &mut cost_cut.cards[..3] {
        card.id = "spiritual-sash".into();
        card.ability = "cutCost".into();
    }
    let mut miracle = input;
    for card in &mut miracle.cards[..3] {
        card.miracle = true;
    }

    for (input, has_descending) in [
        (dream, true),
        (flash, false),
        (different_direct_membership, true),
        (cost_cut, true),
        (miracle, true),
    ] {
        config.generator = GROUPED_GENERATOR.into();
        let (legacy, _) = run(&input, &config, &costs);
        assert_eq!(legacy.contains(&descending), has_descending);

        config.generator = GROUPED_GENERATOR_V7.into();
        let (actual, _) = run(&input, &config, &costs);
        assert_eq!(actual.contains(&descending), has_descending);
    }
}
