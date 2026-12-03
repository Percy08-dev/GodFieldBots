//! Direct subset enumeration and directed ordered joins over the acting player's visible slots.
use super::*;

const SLOTS: usize = 18;
const ORDERED_FAMILIES: usize = 4;
const MAX_DISCARD_V7: usize = 5;

fn discard_maximum(s: &Space<'_>) -> usize {
    if s.config.generator == GROUPED_GENERATOR_V7 && !s.input.end_times {
        s.maximum.min(MAX_DISCARD_V7)
    } else {
        s.maximum
    }
}

fn passive_numeric_armor(card: &rules::Card) -> bool {
    !card.miracle
        && card.kind == "armor"
        && card.defense > 0
        && card.ability.is_empty()
        && card.role("numeric_defense")
}

fn interchangeable_smaller(s: &Space<'_>) -> [u32; SLOTS] {
    let mut lower = [0; SLOTS];
    let slots = s.choices(Family::Defense);
    let direct = s.input.defense_direct.unwrap_or(0);
    let directly_usable = |slot| direct & slot_bit(slot) != 0;
    // Choices follow physical slot order. Only a contiguous run of the same
    // passive defense class can be normalized by the preceding slot alone.
    for (index, &right) in slots.iter().enumerate() {
        let card = &s.input.cards[right];
        if !passive_numeric_armor(card) {
            continue;
        }
        for &left in &slots[..index] {
            let other = &s.input.cards[left];
            if other.id == card.id
                && directly_usable(left) == directly_usable(right)
                && passive_numeric_armor(other)
            {
                lower[right] |= slot_bit(left);
            }
        }
    }
    lower
}

fn slot_bit(slot: usize) -> u32 {
    1 << slot
}

fn next_slot(mask: &mut u32, rotation: u32) -> Option<usize> {
    if *mask == 0 {
        return None;
    }
    let slot = (mask.rotate_right(rotation).trailing_zeros() + rotation) % u32::BITS;
    *mask &= !slot_bit(slot as usize);
    Some(slot as usize)
}

#[derive(Clone, Copy)]
enum Role {
    Weapon,
    AdditionalArtifact,
    Wand,
    WeaponMiracle,
    AdditionalMiracle,
    AttackSupport,
    Aura,
    Mirage,
    Defense,
    FirstDefense,
    Solo,
}

fn role(card: &rules::Card, family: Family) -> Option<Role> {
    match family {
        Family::Offense if card.miracle => match (card.subclass.as_str(), card.ability.as_str()) {
            ("weapon", _) => Some(Role::WeaponMiracle),
            ("additional_weapon", _) => Some(Role::AdditionalMiracle),
            ("attack_support", "doubleAtk") => Some(Role::Aura),
            ("attack_support", "attackEveryEnemy") => Some(Role::Mirage),
            ("attack_support", _) => Some(Role::AttackSupport),
            _ => None,
        },
        Family::Offense if card.additional() => Some(if card.ability == "setElement" {
            Role::Wand
        } else {
            Role::AdditionalArtifact
        }),
        Family::Offense if card.role("weapon") => Some(Role::Weapon),
        Family::Defense if rules::defense_kind(card).is_some() => {
            Some(if card.ability == "filterAtkElement" {
                Role::FirstDefense
            } else {
                Role::Defense
            })
        }
        Family::Utility if rules::UTILITY.contains(&card.id.as_str()) => Some(Role::Solo),
        Family::Status if card.subclass == "status" => Some(Role::Solo),
        _ => None,
    }
}

#[derive(Default)]
struct Roles {
    roots: u32,
    follow: u32,
    follow_miracle: u32,
    weapon_miracles: u32,
    additional_attack_boundary: u32,
    cost_cut: u32,
}

impl Roles {
    fn new(s: &Space<'_>, family: Family) -> Self {
        let mut roles = Self::default();
        let order_primary_miracles =
            family == Family::Offense && s.config.generator == GROUPED_GENERATOR_V7;
        for &slot in s.choices(family) {
            let card = &s.input.cards[slot];
            let bit = slot_bit(slot);
            if card.ability == "cutCost" {
                roles.cost_cut |= bit;
            }
            let slot_role = role(card, family);
            if order_primary_miracles
                && matches!(slot_role, Some(Role::AdditionalMiracle | Role::Aura))
            {
                roles.additional_attack_boundary |= bit;
            }
            match slot_role {
                Some(Role::Weapon | Role::FirstDefense | Role::Solo) => roles.roots |= bit,
                Some(Role::AdditionalArtifact | Role::Wand | Role::Defense) => {
                    roles.roots |= bit;
                    roles.follow |= bit;
                }
                Some(Role::WeaponMiracle) => {
                    roles.roots |= bit;
                    roles.weapon_miracles |= bit;
                }
                Some(Role::AdditionalMiracle) => {
                    roles.roots |= bit;
                    roles.follow |= bit;
                    roles.follow_miracle |= bit;
                }
                Some(Role::AttackSupport | Role::Aura | Role::Mirage) => {
                    roles.follow |= bit;
                    roles.follow_miracle |= bit;
                }
                None => (),
            }
        }
        roles
    }

    fn followers(&self, s: &Space<'_>, root: usize) -> u32 {
        if self.weapon_miracles & slot_bit(root) == 0 {
            return self.follow;
        }
        let id = &s.input.cards[root].id;
        let mut miracles = self.weapon_miracles;
        let mut follow = self.follow_miracle;
        while let Some(slot) = next_slot(&mut miracles, 0) {
            if s.input.cards[slot].id == *id {
                follow |= slot_bit(slot);
            }
        }
        follow
    }
}

struct Ordered {
    family: Family,
    // Space already caps the prefix length at SLOTS.
    maximum: u32,
    roles: Roles,
    roots: u32,
    rotation: u32,
    refs: [usize; SLOTS],
    available: [u32; SLOTS],
    depth: usize,
    used: u32,
    followers: u32,
}

impl Ordered {
    fn new(s: &Space<'_>, family: Family) -> Self {
        let maximum = if family == Family::Defense && s.input.flash {
            s.maximum.min(1)
        } else {
            s.maximum
        };
        Self {
            family,
            maximum: maximum as u32,
            roles: Roles::new(s, family),
            roots: 0,
            rotation: 0,
            refs: [0; SLOTS],
            available: [0; SLOTS],
            depth: 0,
            used: 0,
            followers: 0,
        }
    }

    fn mandatory(&mut self, c: &mut Collector<'_>) -> Step<()> {
        let mut roots = self.roles.roots;
        while let Some(slot) = next_slot(&mut roots, 0) {
            c.tick(true)?;
            let analysis = c.space.analysis(self.family, &[slot]);
            if analysis.viable {
                self.roots |= slot_bit(slot);
                offer_ordered(c, self.family, &[slot], &analysis, true)?;
            } else {
                c.prunes += 1;
            }
        }
        Ok(())
    }

    fn push(&mut self, s: &Space<'_>, slot: usize, lower: Option<&[u32; SLOTS]>) {
        self.used |= slot_bit(slot);
        self.refs[self.depth] = slot;
        let cut = if s.input.cards[slot].miracle {
            self.roles.cost_cut
        } else {
            0
        };
        self.available[self.depth] = if self.depth + 1 < self.maximum as usize {
            // Additional miracles and Aura close the primary-miracle prefix.
            let blocked_miracles = if self.used & self.roles.additional_attack_boundary != 0 {
                self.roles.weapon_miracles
            } else {
                0
            };
            (self.followers | cut)
                & !(self.used | blocked_miracles | lower.map_or(0, |mask| mask[slot]))
        } else {
            0
        };
        self.depth += 1;
    }

    /// One actual extension or exhaustion. The fixed stack retains the raw effect order.
    fn advance(&mut self, c: &mut Collector<'_>, lower: Option<&[u32; SLOTS]>) -> Step<bool> {
        loop {
            if self.depth == 0 {
                let Some(root) = next_slot(&mut self.roots, self.rotation) else {
                    return Ok(false);
                };
                self.followers = self.roles.followers(c.space, root);
                self.push(c.space, root, lower);
            }
            let Some(slot) = next_slot(&mut self.available[self.depth - 1], self.rotation) else {
                self.depth -= 1;
                self.used &= !slot_bit(self.refs[self.depth]);
                continue;
            };
            c.tick(false)?;
            self.refs[self.depth] = slot;
            let refs = &self.refs[..self.depth + 1];
            let analysis = c.space.analysis(self.family, refs);
            if analysis.viable {
                offer_ordered(c, self.family, refs, &analysis, false)?;
                self.push(c.space, slot, lower);
            } else {
                c.prunes += 1;
            }
            return Ok(true);
        }
    }
}

fn offer_ordered(
    c: &mut Collector<'_>,
    family: Family,
    refs: &[usize],
    facts: &Analysis,
    mandatory: bool,
) -> Step<()> {
    if !facts.complete {
        return Ok(());
    }
    if family == Family::Defense {
        c.tick(mandatory)?;
        c.offer_with_analysis(
            Proposal::new("respond", "omitted", refs.to_vec()),
            mandatory,
            Some((family, facts)),
        )?;
    } else {
        for target in &c.space.input.targets {
            if !facts.opponent_only || target == "opponent" {
                c.tick(mandatory)?;
                c.offer_with_analysis(
                    Proposal::new("play_sequence", target, refs.to_vec()),
                    mandatory,
                    Some((family, facts)),
                )?;
            }
        }
    }
    Ok(())
}

fn choose(n: usize, k: usize) -> u64 {
    if k > n {
        return 0;
    }
    (0..k.min(n - k)).fold(1, |total, i| total * (n - i) as u64 / (i + 1) as u64)
}

/// Fixed-population masks in numeric order, equivalent to colexicographic rank.
fn unrank(n: usize, mut k: usize, mut rank: u64) -> u32 {
    let mut bits = 0;
    for slot in (0..n).rev() {
        if k == 0 {
            break;
        }
        let predecessors = choose(slot, k);
        if predecessors <= rank {
            bits |= slot_bit(slot);
            rank -= predecessors;
            k -= 1;
        }
    }
    bits
}

#[derive(Clone, Copy, Default)]
struct Combination {
    k: usize,
    bits: u32,
    remaining: u64,
}

impl Combination {
    fn next(&mut self, n: usize, rng: &mut PythonRng) -> Result<u32> {
        if self.bits == 0 {
            self.remaining = choose(n, self.k);
            self.bits = unrank(n, self.k, rng.range(self.remaining)?);
        }
        let bits = self.bits;
        self.remaining -= 1;
        if self.remaining > 0 {
            let lowest = bits & bits.wrapping_neg();
            let upper = bits + lowest;
            let next = upper | ((upper ^ bits) >> 2) / lowest;
            self.bits = if next < slot_bit(n) {
                next
            } else {
                slot_bit(self.k) - 1
            };
        }
        Ok(bits)
    }
}

struct Discard {
    lengths: [Combination; SLOTS - 1],
    active: VecDeque<usize>,
}

impl Discard {
    fn new(n: usize, maximum: usize) -> Self {
        let maximum = n.min(maximum);
        let mut active = VecDeque::with_capacity(maximum.saturating_sub(1));
        let mut lengths = [Combination::default(); SLOTS - 1];
        for k in [maximum, 2, (maximum + 2) / 2]
            .into_iter()
            .chain(2..=maximum)
        {
            if (2..=maximum).contains(&k) && lengths[k - 2].k == 0 {
                lengths[k - 2].k = k;
                active.push_back(k - 2);
            }
        }
        Self { lengths, active }
    }

    fn advance(&mut self, c: &mut Collector<'_>, rng: &mut PythonRng) -> Step<bool> {
        let Some(index) = self.active.pop_front() else {
            return Ok(false);
        };
        c.tick(false)?;
        let slots = c.space.choices(Family::Discard);
        let cursor = &mut self.lengths[index];
        let mut bits = cursor.next(slots.len(), rng)?;
        let mut refs = Vec::with_capacity(cursor.k);
        while let Some(i) = next_slot(&mut bits, 0) {
            refs.push(slots[i]);
        }
        c.offer(Proposal::new(discard_kind(c.space), "omitted", refs), false)?;
        if cursor.remaining > 0 {
            self.active.push_back(index);
        }
        Ok(true)
    }
}

fn discard_kind(s: &Space<'_>) -> &'static str {
    if s.input.end_times {
        "sacrifice"
    } else {
        "discard"
    }
}

enum Job {
    Fixed,
    Ordered(usize),
    Discard,
}

struct Discovery {
    fixed: Fixed,
    ordered: [Option<Ordered>; ORDERED_FAMILIES],
    discard: Option<Discard>,
    active: VecDeque<Job>,
}

impl Discovery {
    fn new(s: &Space<'_>) -> Self {
        let families = s.families();
        let mut active = VecDeque::with_capacity(1 + families.len());
        active.push_back(Job::Fixed);
        let mut ordered = std::array::from_fn(|_| None);
        let mut discard = None;
        for (i, family) in families.into_iter().enumerate() {
            if family == Family::Discard {
                discard = Some(Discard::new(s.choices(family).len(), discard_maximum(s)));
                active.push_back(Job::Discard);
            } else {
                ordered[i] = Some(Ordered::new(s, family));
                active.push_back(Job::Ordered(i));
            }
        }
        Self {
            fixed: Fixed::new(),
            ordered,
            discard,
            active,
        }
    }

    fn prefix_capacity(&self, defense_mask_bytes: usize) -> u64 {
        let bytes = size_of::<Self>()
            + defense_mask_bytes
            + self.active.capacity() * size_of::<Job>()
            + self
                .discard
                .as_ref()
                .map_or(0, |d| d.active.capacity() * size_of::<usize>());
        bytes.div_ceil(32) as u64
    }

    fn mandatory(&mut self, c: &mut Collector<'_>) -> Step<()> {
        for p in c.space.mandatory() {
            c.tick(true)?;
            c.offer(p, true)?;
        }
        for job in &self.active {
            match *job {
                Job::Fixed => (),
                Job::Ordered(i) => self.ordered[i].as_mut().unwrap().mandatory(c)?,
                Job::Discard => {
                    for &slot in c.space.choices(Family::Discard) {
                        c.tick(true)?;
                        c.offer(
                            Proposal::new(discard_kind(c.space), "omitted", vec![slot]),
                            true,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn walk(
        &mut self,
        c: &mut Collector<'_>,
        rng: &mut PythonRng,
        defense_lower: Option<&[u32; SLOTS]>,
    ) -> Step<()> {
        for ordered in self.ordered.iter_mut().flatten() {
            if ordered.roots != 0 && ordered.maximum > 1 {
                // One seeded cyclic physical-slot priority for this family.
                ordered.rotation = rng.range(c.space.input.cards.len() as u64)? as u32;
            }
        }
        while let Some(job) = self.active.pop_front() {
            let visited = match job {
                Job::Fixed => {
                    if let Some(proposal) = self.fixed.next(c)? {
                        c.offer(proposal, false)?;
                        true
                    } else {
                        false
                    }
                }
                Job::Ordered(i) => self.ordered[i]
                    .as_mut()
                    .unwrap()
                    .advance(c, defense_lower)?,
                Job::Discard => self.discard.as_mut().unwrap().advance(c, rng)?,
            };
            if visited {
                self.active.push_back(job);
            }
        }
        Ok(())
    }
}

fn fixed_totals(s: &Space<'_>, counter: &mut Counter<'_>, bounded: &mut bool) -> Result<Totals> {
    let mut t = Totals::default();
    let bases = s.basic_count();
    t.add(
        bases,
        0,
        0,
        if s.input.choice == "buy_accept_reject" {
            bases
        } else {
            0
        },
        bases,
        0,
    );
    if s.input.choice != "turn_action" {
        return Ok(t);
    }
    let targets = s.input.targets.len();
    let buy = (s.input.trade[2].len() * targets) as u64;
    let hand = s.input.cards.iter().filter(|c| c.hand).count();
    let sell = if s.config.max_sequence_length >= 2 {
        s.input.trade[1]
            .iter()
            .map(|&slot| hand - usize::from(s.input.cards[slot].hand))
            .sum::<usize>() as u64
            * targets as u64
    } else {
        0
    };
    let phenomena = s.input.phenomena.len() as u64;
    t.add(
        buy + sell + phenomena,
        buy + sell * 2 + phenomena,
        buy + sell,
        0,
        buy + sell + phenomena,
        0,
    );
    if !s.input.trade[0].is_empty() {
        let mut unique = HashSet::new();
        for allocation in &s.allocations {
            if !*bounded || !counter.tick()? {
                *bounded = false;
                break;
            }
            unique.insert(allocation);
        }
        let raw = s.allocations.len() as u64 * s.input.trade[0].len() as u64;
        let distinct = if *bounded {
            unique.len() as u64 * s.input.trade[0].len() as u64
        } else {
            raw
        };
        t.add(
            distinct,
            distinct,
            0,
            distinct,
            raw,
            if *bounded { raw - distinct } else { raw },
        );
    }
    Ok(t)
}

fn precount_grouped(
    s: &Space<'_>,
    costs: &Costs,
    clock: &mut Clock,
    discovery: &Discovery,
    prefix_capacity: u64,
) -> Result<(Precount, BTreeSet<String>)> {
    let started = clock.now()?;
    let mut counter = Counter {
        states: 0,
        reasons: BTreeSet::new(),
        deadline: started + s.config.count_milliseconds as f64 / 1000.,
        clock,
        config: s.config,
    };
    let mut bounded = counter.tick()?;
    let mut t = fixed_totals(s, &mut counter, &mut bounded)?;
    let mut ordered_upper = false;
    for ordered in discovery.ordered.iter().flatten() {
        bounded = bounded && counter.tick()?;
        let mut prefixes = u64::from(ordered.roles.roots.count_ones());
        ordered_upper |= prefixes != 0;
        let size = s.choices(ordered.family).len();
        let targets = if ordered.family == Family::Defense {
            1
        } else {
            s.input.targets.len() as u64
        };
        for depth in 1..=(ordered.maximum as usize).min(size) {
            let complete = mul(&[prefixes, targets]);
            t.prefixes = add(&[t.prefixes, prefixes]);
            t.add(
                complete,
                mul(&[complete, depth as u64]),
                if ordered.family == Family::Defense {
                    0
                } else {
                    complete
                },
                0,
                add(&[prefixes, complete]),
                prefixes,
            );
            // Count all unused slots for the next level. Roles, payment and completion
            // can only narrow this bound, so the count never needs another ordered walk.
            prefixes = mul(&[prefixes, (size - depth) as u64]);
        }
    }
    if discovery.discard.is_some() {
        bounded = bounded && counter.tick()?;
        let size = s.choices(Family::Discard).len();
        for k in 1..=discard_maximum(s).min(size) {
            let count = choose(size, k);
            t.prefixes = add(&[t.prefixes, count]);
            t.add(count, mul(&[count, k as u64]), 0, 0, count, 0);
        }
    }
    let exact = bounded && !ordered_upper;
    let estimate = costs.estimate(
        t.complete,
        t.elements,
        s.config.max_sequence_length,
        t.complete,
        t.elements,
        prefix_capacity,
    )?;
    let saturated = [
        t.complete,
        t.prefixes,
        t.attempts,
        t.excluded,
        t.targets,
        t.numeric_variants,
        t.elements,
        estimate.preparation,
        estimate.operations,
        estimate.storage,
        estimate.largest,
    ]
    .contains(&SAT);
    let admitted = exact
        && !saturated
        && t.complete > 0
        && t.complete
            <= s.config
                .max_candidates
                .min(s.config.max_temporary_candidates) as u64
        && t.attempts <= s.config.max_expansions
        && estimate.fits(costs);
    Ok((
        Precount {
            mode: if exact { "exact" } else { "upper_bound" }.into(),
            saturated,
            count_states: counter.states,
            totals: t,
            preparation_bytes: estimate.preparation,
            scoring_operations: estimate.operations,
            storage_bytes: estimate.storage,
            full_enumeration_admitted: admitted,
        },
        counter.reasons,
    ))
}

pub(super) fn generate_v7(
    input: &Input,
    config: &Config,
    costs: &Costs,
    rng: &mut PythonRng,
    clock: &mut Clock,
) -> Result<(SearchColumns, SearchEvidence)> {
    generate(input, config, costs, rng, clock)
}

#[deprecated(note = "Legacy grouped v6 enumeration. Use Native grouped v7 for new HPO runs.")]
pub(super) fn generate_v6(
    input: &Input,
    config: &Config,
    costs: &Costs,
    rng: &mut PythonRng,
    clock: &mut Clock,
) -> Result<(SearchColumns, SearchEvidence)> {
    generate(input, config, costs, rng, clock)
}

fn generate(
    input: &Input,
    config: &Config,
    costs: &Costs,
    rng: &mut PythonRng,
    clock: &mut Clock,
) -> Result<(SearchColumns, SearchEvidence)> {
    let count_started = clock.now()?;
    let space = Space::new(input, config)?;
    costs.estimate(0, 0, config.max_sequence_length, 0, 0, 0)?;
    let before = rng.snapshot();
    let mut discovery = Discovery::new(&space);
    // A defense decision has no other ordered families.
    let defense_lower = (config.generator == GROUPED_GENERATOR_V7
        && input.choice == "defense"
        && input.awake
        && !input.flash)
        .then(|| interchangeable_smaller(&space));
    let prefix_capacity = discovery.prefix_capacity(defense_lower.as_ref().map_or(0, size_of_val));
    let (precount, reasons) = precount_grouped(&space, costs, clock, &discovery, prefix_capacity)?;
    let search_started = clock.now()?;
    let mut c = Collector::new(
        &space,
        costs,
        clock,
        search_started,
        reasons,
        Some(prefix_capacity),
    );
    if let Err(e) = discovery.mandatory(&mut c) {
        return Err(match e {
            StepError::Failed(e) => e,
            StepError::Limit => error("mandatory limit"),
        });
    }
    let traversal = discovery.walk(&mut c, rng, defense_lower.as_ref());
    finish_columns(
        c,
        traversal,
        precount,
        rng,
        before,
        count_started,
        search_started,
    )
}
