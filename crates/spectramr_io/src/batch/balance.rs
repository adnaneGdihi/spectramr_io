//! The plan of a multi-domain loader: which balancing mode, in which domain order, how many
//! batches an epoch holds. It reproduces the Python balancers' (`site_balancer`,
//! `domain_labelled_balancer`, `federated_balancer`) checks and their messages, in their order.
//! Nothing here names Python; `balance_run` walks the plan over the domains' batch streams.

use std::fmt;

/// The class of exception the binding raises for a refused plan.
#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    Value(String),
    /// `NotImplementedError`: a weight the mode cannot honour.
    Unsupported(String),
    Overflow(String),
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value(m) | Self::Unsupported(m) | Self::Overflow(m) => f.write_str(m),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    RoundRobin,
    Stratified,
    Concat,
    DomainLabelled,
    Federated,
    /// `ChainedDomainLoader`: not a balancing strategy, it has its own constructor.
    Chained,
}

/// The strategy names `build_balancer` accepts, in its order.
pub const STRATEGIES: [&str; 5] = [
    "round_robin",
    "stratified",
    "concat",
    "domain_labelled",
    "federated_blocks",
];

impl Mode {
    pub fn parse(strategy: &str) -> Option<Mode> {
        Some(match strategy {
            "round_robin" => Mode::RoundRobin,
            "stratified" => Mode::Stratified,
            "concat" => Mode::Concat,
            "domain_labelled" => Mode::DomainLabelled,
            "federated_blocks" => Mode::Federated,
            _ => return None,
        })
    }
}

/// Python's `repr` of a `str`.
pub fn py_str(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// What a constructor is given: the domain names in order, the weights (empty: none), the
/// weights' `repr` for messages, and the federated round's `local_epochs`.
pub struct Request<'a> {
    pub strategy: &'a str,
    pub names: &'a [String],
    pub weights: &'a [(String, f64)],
    pub weights_repr: &'a str,
    pub local_epochs: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct Plan {
    pub mode: Mode,
    pub n: usize,
    /// Round robin: the domains visited in one cycle, interleaved by weight.
    pub schedule: Vec<usize>,
    pub local_epochs: usize,
}

/// `_weights_are_uniform`: no weights, or every weight within 1e-9 of the first.
pub fn uniform(weights: &[(String, f64)]) -> bool {
    weights
        .first()
        .is_none_or(|(_, first)| weights.iter().all(|(_, v)| (v - first).abs() < 1e-9))
}

fn at_least_two(n: usize) -> Result<(), Fault> {
    if n < 2 {
        return Err(Fault::Value(format!(
            "Balancer needs at least 2 loaders; got {n}."
        )));
    }
    Ok(())
}

/// The most visits one domain may take in a cycle; larger weights would only exhaust memory.
const MAX_VISITS: f64 = 1_048_576.0;

/// `max(1, round(weight))` with Python's round-half-to-even.
fn visits(weight: f64) -> Result<usize, Fault> {
    if weight.is_nan() {
        return Err(Fault::Value("cannot convert float NaN to integer".into()));
    }
    if weight.is_infinite() {
        return Err(Fault::Overflow(
            "cannot convert float infinity to integer".into(),
        ));
    }
    let r = weight.round_ties_even();
    if r > MAX_VISITS {
        return Err(Fault::Value(format!(
            "domain weight {weight} asks for more than {MAX_VISITS} visits per cycle"
        )));
    }
    Ok(r.max(1.0) as usize)
}

/// Each domain `visits(weight)` times per cycle, interleaved (`[a, b, b, b]` is `a b | b | b`).
fn schedule(names: &[String], weights: &[(String, f64)]) -> Result<Vec<usize>, Fault> {
    let mut counts = Vec::with_capacity(names.len());
    for name in names {
        let w = weights
            .iter()
            .find(|(k, _)| k == name)
            .map_or(1.0, |(_, v)| *v);
        counts.push(visits(w)?);
    }
    let rounds = counts.iter().copied().max().unwrap_or(0);
    let mut out = Vec::new();
    for r in 0..rounds {
        out.extend((0..names.len()).filter(|&d| counts[d] > r));
    }
    Ok(out)
}

impl Plan {
    /// `build_balancer(loaders, strategy, weights, local_epochs)`'s checks, in its order.
    /// `lens` are the domains' loader lengths (the federated mode refuses an empty one).
    pub fn new(req: &Request<'_>, lens: &[usize]) -> Result<Plan, Fault> {
        let n = req.names.len();
        let Some(mode) = Mode::parse(req.strategy) else {
            if let Some(e) = req.local_epochs {
                return Err(Fault::Value(format!(
                    "local_epochs={e}: only 'federated_blocks' reads it"
                )));
            }
            return Err(Fault::Value(format!(
                "Unknown balancing strategy: {}. Must be one of: {}.",
                req.strategy,
                STRATEGIES.join(", ")
            )));
        };
        let mut plan = Plan {
            mode,
            n,
            schedule: Vec::new(),
            local_epochs: 0,
        };
        if mode != Mode::Federated
            && let Some(e) = req.local_epochs
        {
            return Err(Fault::Value(format!(
                "local_epochs={e}: only 'federated_blocks' reads it"
            )));
        }
        match mode {
            Mode::RoundRobin => {
                at_least_two(n)?;
                plan.schedule = schedule(req.names, req.weights)?;
            }
            Mode::Stratified | Mode::Concat => {
                at_least_two(n)?;
                if !uniform(req.weights) {
                    return Err(Fault::Unsupported(format!(
                        "StratifiedBalancer received non-uniform domain weights ({}), but its \
                         per-step composite ({{name: batch}}) yields one batch per domain per \
                         step and cannot differentially oversample. Use uniform weights here, or \
                         select 'round_robin' balancing (which honours per-domain weights).",
                        req.weights_repr
                    )));
                }
            }
            Mode::DomainLabelled => {
                at_least_two(n)?;
                if n != 2 {
                    let names: Vec<String> = req.names.iter().map(|s| py_str(s)).collect();
                    return Err(Fault::Value(format!(
                        "DomainLabelledBalancer stamps a binary domain label and needs exactly \
                         2 domains; got {n} ([{}]).",
                        names.join(", ")
                    )));
                }
                if !uniform(req.weights) {
                    return Err(Fault::Unsupported(format!(
                        "DomainLabelledBalancer received non-uniform domain weights ({}); it \
                         draws one batch per domain per step and cannot oversample. Use uniform \
                         weights or 'round_robin' balancing.",
                        req.weights_repr
                    )));
                }
            }
            Mode::Federated => {
                if !uniform(req.weights) {
                    return Err(Fault::Value(format!(
                        "federated_blocks weighs clients by sample count (FedAvg n_k); \
                         per-domain weights {} are not read here",
                        req.weights_repr
                    )));
                }
                let Some(epochs) = req.local_epochs else {
                    return Err(Fault::Value(
                        "balancing 'federated_blocks' needs training.federated_config".into(),
                    ));
                };
                at_least_two(n)?;
                if epochs < 1 {
                    return Err(Fault::Value(format!(
                        "local_epochs must be >= 1, got {epochs}"
                    )));
                }
                for (name, len) in req.names.iter().zip(lens) {
                    if *len < 1 {
                        return Err(Fault::Value(format!(
                            "client {} has an empty train loader",
                            py_str(name)
                        )));
                    }
                }
                plan.local_epochs = epochs as usize;
            }
            Mode::Chained => {}
        }
        Ok(plan)
    }

    /// `ChainedDomainLoader(loaders)`: at least one site.
    pub fn chained(n: usize) -> Result<Plan, Fault> {
        if n == 0 {
            return Err(Fault::Value(
                "ChainedDomainLoader needs at least one site loader".into(),
            ));
        }
        Ok(Plan {
            mode: Mode::Chained,
            n,
            schedule: Vec::new(),
            local_epochs: 0,
        })
    }

    /// Batches in one epoch, given the domains' loader lengths now.
    pub fn len(&self, lens: &[usize]) -> usize {
        match self.mode {
            Mode::RoundRobin => lens.iter().copied().max().unwrap_or(0) * self.schedule.len(),
            Mode::Stratified | Mode::Concat => lens.iter().copied().min().unwrap_or(0),
            Mode::DomainLabelled => lens.first().copied().unwrap_or(0),
            Mode::Federated => lens.iter().map(|l| self.local_epochs * l).sum(),
            Mode::Chained => lens.iter().sum(),
        }
    }

    pub fn is_empty(&self, lens: &[usize]) -> bool {
        self.len(lens) == 0
    }
}
