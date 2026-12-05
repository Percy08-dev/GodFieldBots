//! HPO6 curriculum control values. Exact decimal arithmetic stays outside game actors.
use serde_json::Value;

type Result<T> = std::result::Result<T, &'static str>;

pub const CAPABILITY: &str = "hpo6;decimal-weights1;count-quota1";
const RECIPE: &str = "hpo-ppo-v2";
const MAX_UPDATE: u64 = i64::MAX as u64;

struct Weight<'a> {
    name: &'a str,
    decimal: &'a str,
    distance: Option<&'a str>,
}

impl Weight<'_> {
    fn digit(&self, place: usize) -> u64 {
        let index = if place == 0 { 0 } else { place + 1 };
        self.decimal
            .as_bytes()
            .get(index)
            .map_or(0, |digit| u64::from(digit - b'0'))
    }
}

fn opponent_order(name: &str) -> Result<(u8, usize, &str)> {
    match name {
        "heuristic" => Ok((0, 0, "")),
        "heuristic_refresh" => Ok((1, 0, "")),
        "self" => Ok((2, 0, "")),
        _ => {
            let distance = name
                .strip_prefix("gen-")
                .filter(|distance| {
                    !distance.is_empty()
                        && !distance.starts_with('0')
                        && distance.bytes().all(|digit| digit.is_ascii_digit())
                })
                .ok_or_else(|| "unsupported training opponent weight name")?;
            Ok((3, distance.len(), distance))
        }
    }
}

fn decimal_sum<'a>(weights: impl Iterator<Item = &'a Weight<'a>>) -> Vec<u64> {
    let mut digits = vec![0];
    for weight in weights {
        let places = weight.decimal.len().saturating_sub(2);
        if digits.len() <= places {
            digits.resize(places + 1, 0);
        }
        for (place, digit) in digits[..=places].iter_mut().enumerate() {
            *digit += weight.digit(place);
        }
    }
    for place in (1..digits.len()).rev() {
        digits[place - 1] += digits[place] / 10;
        digits[place] %= 10;
    }
    digits
}

fn parse(descriptor: &Value) -> Result<(u64, Vec<Weight<'_>>)> {
    if descriptor.as_object().is_none_or(|v| v.len() != 3) {
        return Err("training opponents requires version, generation interval and weights");
    }
    if descriptor["version"].as_str() != Some("2") {
        return Err("exact allocation requires training opponents version 2");
    }
    let interval = descriptor["generation_interval_updates"]
        .as_number()
        .map(|value| value.as_str())
        .filter(|value| {
            !value.starts_with('0') && value.bytes().all(|digit| digit.is_ascii_digit())
        })
        .ok_or_else(|| "generation_interval_updates requires a positive integer")?
        .parse::<u64>()
        .unwrap_or(MAX_UPDATE + 1);
    let mut entries = Vec::new();
    for (name, amount) in descriptor["weights"]
        .as_object()
        .ok_or("training opponent weights must be an object")?
    {
        let order = opponent_order(name)?;
        let decimal = amount.as_str().ok_or("canonical decimal weight required")?;
        let fractional = decimal.strip_prefix("0.").is_some_and(|digits| {
            digits
                .as_bytes()
                .last()
                .is_some_and(|digit| matches!(digit, b'1'..=b'9'))
                && digits.bytes().all(|digit| digit.is_ascii_digit())
        });
        if !matches!(decimal, "0" | "1") && !fractional {
            return Err("training opponent weight requires a canonical decimal");
        }
        entries.push((
            order,
            Weight {
                name,
                decimal,
                distance: (order.0 == 3).then_some(order.2),
            },
        ));
    }
    let total = decimal_sum(entries.iter().map(|entry| &entry.1));
    if total[0] != 1 || total[1..].iter().any(|&digit| digit != 0) {
        return Err("training opponent weights must sum exactly to 1");
    }
    entries.sort_unstable_by_key(|entry| entry.0);
    Ok((interval, entries.into_iter().map(|entry| entry.1).collect()))
}

/// Check the v2 declaration at a configuration boundary. Existing readers
/// continue to own all other config fields and legacy recipe validation.
pub fn validate_contract(config: &Value) -> Result<()> {
    let (owner, recipe_key) = config
        .get("hpo_spec")
        .map_or((config, "training"), |spec| (spec, "training_recipe"));
    let descriptor = owner.get("training_opponents");
    let recipe = owner.get(recipe_key).unwrap_or(&Value::Null);
    let declared_v2 = descriptor
        .and_then(|value| value.get("version"))
        .and_then(Value::as_str)
        == Some("2");
    let recipe_v2 = recipe.get("version").and_then(Value::as_str) == Some(RECIPE);
    let misplaced_v2 = recipe_key == "training_recipe"
        && config
            .get("training_opponents")
            .and_then(|value| value.get("version"))
            .and_then(Value::as_str)
            == Some("2");
    if declared_v2 != recipe_v2 || misplaced_v2 {
        return Err("HPO training recipe version differs from its training_opponents declaration");
    }
    if let Some(descriptor) = descriptor.filter(|_| declared_v2) {
        if owner["schema_version"].as_u64() != Some(6)
            || !recipe["collection_games"]
                .as_u64()
                .is_some_and(|g| (1..=65536).contains(&g))
        {
            return Err("HPO6 curriculum requires 1..65536 collection games");
        }
        parse(descriptor)?;
    }
    Ok(())
}

fn resolve_update(distance: &str, completed_updates: u64, interval: u64) -> Option<u64> {
    let elapsed = completed_updates / interval;
    let distance = distance.parse::<u64>().ok()?;
    (distance <= elapsed).then(|| (elapsed - distance + 1) * interval)
}

pub fn generation_update(name: &str, completed_updates: u64, interval: u64) -> Result<Option<u64>> {
    let (kind, _, distance) = opponent_order(name)?;
    if kind != 3 || completed_updates > MAX_UPDATE || interval == 0 {
        return Err("invalid historical opponent generation request");
    }
    Ok(resolve_update(distance, completed_updates, interval))
}

fn quota(weight: &Weight<'_>, games: u64, total: &[u64]) -> u64 {
    // Compare games * weight and proposed_count * total by carrying their
    // difference from the last decimal place. Only its sign is needed.
    let mut low = 0;
    let mut high = games;
    while low < high {
        let count = (low + high).div_ceil(2);
        let mut carry = 0;
        for (place, digit) in total.iter().enumerate().rev() {
            let difference = (games * weight.digit(place)) as i64 - (count * digit) as i64;
            carry = (carry + difference).div_euclid(10);
        }
        if carry >= 0 {
            low = count;
        } else {
            high = count - 1;
        }
    }
    low
}

pub fn allocate(
    descriptor: &Value,
    games: u64,
    completed_updates: u64,
) -> Result<Vec<(&str, u64)>> {
    if !(1..=65536).contains(&games) || completed_updates > MAX_UPDATE {
        return Err("invalid HPO curriculum games/update count");
    }
    let (interval, mut active) = parse(descriptor)?;
    active.retain(|weight| {
        weight.decimal != "0"
            && weight.distance.is_none_or(|distance| {
                resolve_update(distance, completed_updates, interval).is_some()
            })
    });
    if active.is_empty() {
        return Err("no eligible positive training opponent weights at this update");
    }
    let total = decimal_sum(active.iter());
    let mut largest = 0;
    let mut remaining = games;
    let mut counts = Vec::with_capacity(active.len());
    for (index, weight) in active.iter().enumerate() {
        if weight.decimal > active[largest].decimal {
            largest = index;
        }
        let count = quota(weight, games, &total);
        counts.push((weight.name, count));
        remaining -= count;
    }
    counts[largest].1 += remaining;
    counts.retain(|(_, count)| *count != 0);
    Ok(counts)
}
