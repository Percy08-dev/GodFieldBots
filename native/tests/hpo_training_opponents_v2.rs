use gf_native::hpo_training_opponents::{allocate, generation_update, validate_contract};
use serde_json::{Value, json};

fn descriptor(weights: &Value) -> Value {
    json!({"version":"2","generation_interval_updates":2,"weights":weights})
}

#[test]
fn shared_exact_allocation() {
    let cases: Value =
        serde_json::from_str(include_str!("fixtures/hpo_training_opponents_v2.json")).unwrap();
    for case in cases["valid"].as_array().unwrap() {
        let games = case["games"].as_u64().unwrap();
        let updates = case["updates"].as_u64().unwrap();
        let descriptor = descriptor(&case["weights"]);
        let counts = allocate(&descriptor, games, updates).unwrap();
        assert_eq!(json!(counts), case["counts"]);
        assert!(
            validate_contract(&json!({"hpo_spec":{
            "schema_version":6,"training_recipe":{"version":"hpo-ppo-v2","collection_games":games},
            "training_opponents":descriptor}}))
            .is_ok()
        );
    }
    for weights in cases["invalid"].as_array().unwrap() {
        let config = json!({"hpo_spec":{"schema_version":6,
            "training_recipe":{"version":"hpo-ppo-v2","collection_games":1},
            "training_opponents":descriptor(weights)}});
        assert!(validate_contract(&config).is_err(), "{weights}");
    }
}

#[test]
fn generation_updates_and_version_binding() {
    assert_eq!(generation_update("gen-1", 1, 2).unwrap(), None);
    assert_eq!(generation_update("gen-1", 3, 2).unwrap(), Some(2));
    assert_eq!(generation_update("gen-1", 7, 2).unwrap(), Some(6));
    assert_eq!(generation_update("gen-3", 7, 2).unwrap(), Some(2));
    assert!(allocate(&descriptor(&json!({"gen-1":"1"})), 1, 0).is_err());
    let mut config = json!({"schema_version":6,
        "training":{"version":"hpo-ppo-v2","collection_games":10},
        "training_opponents":descriptor(&json!({"self":"1"}))});
    assert!(validate_contract(&config).is_ok());
    config["training"]["version"] = json!("hpo-ppo-v1");
    assert!(validate_contract(&config).is_err());
    config.as_object_mut().unwrap().remove("training_opponents");
    assert!(validate_contract(&config).is_ok());
    config["training"]["version"] = json!("hpo-ppo-v2");
    assert!(validate_contract(&config).is_err());
}
