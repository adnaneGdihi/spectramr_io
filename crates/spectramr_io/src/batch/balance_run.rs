//! The walk of a `Plan` over the domains' batch streams, one step per `next`. It mirrors the
//! Python balancers' generators call for call: a stream is started (`iter(loader)`) at the point
//! the generator first iterates it, a finished stream is restarted where the generator restarts
//! it, and a length is read where the generator reads it, so each loader sees the same calls in
//! the same order (its pass counter, hence its shuffle, moves identically). Draws no random
//! numbers. A source error or an exhausted restart ends the walk.

use super::balance::{Mode, Plan};

/// The domains' streams. `start(d)` replaces domain `d`'s stream by a fresh pass.
pub trait Source {
    type Item;
    type Err;
    fn start(&mut self, d: usize) -> Result<(), Self::Err>;
    fn pull(&mut self, d: usize) -> Result<Option<Self::Item>, Self::Err>;
    fn len(&mut self, d: usize) -> Result<usize, Self::Err>;
}

/// One step of the walk.
#[derive(Debug, PartialEq)]
pub enum Emit<T> {
    /// Round robin: a batch of domain `d`.
    Domain(usize, T),
    /// Stratified / concat: one batch per domain, in declaration order.
    Composite(Vec<T>),
    /// Domain labelled: the source batch and the target batch of one step.
    Merged(T, T),
    /// Federated: a batch of client `domain`; `end` marks the last of its block.
    Block { domain: usize, item: T, end: bool },
    /// Chained: the site is about to start (its model must be swapped in before its batches).
    Site(usize),
    /// Chained: a batch of the current site.
    Item(T),
}

#[derive(Debug, PartialEq)]
pub enum Stop<E> {
    Source(E),
    /// Domain `d` yielded nothing even after a restart (an empty loader, or shorter than its `len`).
    Exhausted(usize),
}

impl<E> From<E> for Stop<E> {
    fn from(e: E) -> Self {
        Stop::Source(e)
    }
}

#[derive(Debug)]
enum State {
    Fresh,
    RoundRobin {
        round: usize,
        pos: usize,
        max_len: usize,
    },
    Stratified {
        step: usize,
        min_len: usize,
    },
    Labelled,
    Federated {
        d: usize,
        epoch: usize,
        remaining: i64,
        open: bool,
        live: bool,
    },
    Chained {
        d: usize,
        announced: bool,
        live: bool,
    },
    Done,
}

#[derive(Debug)]
pub struct Driver {
    plan: Plan,
    state: State,
}

/// A batch of `d`, restarting its stream once when it has run out.
fn cycled<S: Source>(src: &mut S, d: usize) -> Result<S::Item, Stop<S::Err>> {
    if let Some(item) = src.pull(d)? {
        return Ok(item);
    }
    src.start(d)?;
    src.pull(d)?.ok_or(Stop::Exhausted(d))
}

impl Driver {
    pub fn new(plan: Plan) -> Self {
        Driver {
            plan,
            state: State::Fresh,
        }
    }

    pub fn advance<S: Source>(
        &mut self,
        src: &mut S,
    ) -> Result<Option<Emit<S::Item>>, Stop<S::Err>> {
        let out = self.step(src);
        if !matches!(out, Ok(Some(_))) {
            self.state = State::Done;
        }
        out
    }

    fn open<S: Source>(&mut self, src: &mut S) -> Result<(), Stop<S::Err>> {
        let n = self.plan.n;
        self.state = match self.plan.mode {
            Mode::RoundRobin | Mode::Stratified | Mode::Concat => {
                for d in 0..n {
                    src.start(d)?;
                }
                let mut lens = Vec::with_capacity(n);
                for d in 0..n {
                    lens.push(src.len(d)?);
                }
                if self.plan.mode == Mode::RoundRobin {
                    State::RoundRobin {
                        round: 0,
                        pos: 0,
                        max_len: lens.into_iter().max().unwrap_or(0),
                    }
                } else {
                    State::Stratified {
                        step: 0,
                        min_len: lens.into_iter().min().unwrap_or(0),
                    }
                }
            }
            // The target stream starts before the source's `for` loop does.
            Mode::DomainLabelled => {
                src.start(1)?;
                src.start(0)?;
                State::Labelled
            }
            Mode::Federated => State::Federated {
                d: 0,
                epoch: 0,
                remaining: 0,
                open: false,
                live: false,
            },
            Mode::Chained => State::Chained {
                d: 0,
                announced: false,
                live: false,
            },
        };
        Ok(())
    }

    fn step<S: Source>(&mut self, src: &mut S) -> Result<Option<Emit<S::Item>>, Stop<S::Err>> {
        if matches!(self.state, State::Fresh) {
            self.open(src)?;
        }
        let n = self.plan.n;
        match &mut self.state {
            State::Fresh | State::Done => Ok(None),
            State::RoundRobin {
                round,
                pos,
                max_len,
            } => {
                if *round >= *max_len || self.plan.schedule.is_empty() {
                    return Ok(None);
                }
                let d = self.plan.schedule[*pos];
                let item = cycled(src, d)?;
                *pos += 1;
                if *pos == self.plan.schedule.len() {
                    *pos = 0;
                    *round += 1;
                }
                Ok(Some(Emit::Domain(d, item)))
            }
            State::Stratified { step, min_len } => {
                if *step >= *min_len {
                    return Ok(None);
                }
                let mut items = Vec::with_capacity(n);
                for d in 0..n {
                    items.push(src.pull(d)?.ok_or(Stop::Exhausted(d))?);
                }
                *step += 1;
                Ok(Some(Emit::Composite(items)))
            }
            State::Labelled => {
                let Some(source) = src.pull(0)? else {
                    return Ok(None);
                };
                let target = cycled(src, 1)?;
                Ok(Some(Emit::Merged(source, target)))
            }
            State::Federated {
                d,
                epoch,
                remaining,
                open,
                live,
            } => loop {
                if *d >= n {
                    return Ok(None);
                }
                if !*open {
                    *remaining = (self.plan.local_epochs * src.len(*d)?) as i64;
                    (*open, *epoch, *live) = (true, 0, false);
                }
                if *epoch >= self.plan.local_epochs {
                    (*d, *open) = (*d + 1, false);
                    continue;
                }
                if !*live {
                    src.start(*d)?;
                    *live = true;
                }
                match src.pull(*d)? {
                    Some(item) => {
                        *remaining -= 1;
                        let end = *remaining == 0;
                        return Ok(Some(Emit::Block {
                            domain: *d,
                            item,
                            end,
                        }));
                    }
                    None => (*live, *epoch) = (false, *epoch + 1),
                }
            },
            State::Chained { d, announced, live } => loop {
                if *d >= n {
                    return Ok(None);
                }
                if !*announced {
                    *announced = true;
                    return Ok(Some(Emit::Site(*d)));
                }
                if !*live {
                    src.start(*d)?;
                    *live = true;
                }
                match src.pull(*d)? {
                    Some(item) => return Ok(Some(Emit::Item(item))),
                    None => (*d, *announced, *live) = (*d + 1, false, false),
                }
            },
        }
    }
}
