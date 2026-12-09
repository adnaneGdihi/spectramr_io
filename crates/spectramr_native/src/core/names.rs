//! The one string-to-enum lookup: a closed table of names, and the refusal that lists them when a
//! name is not in it. Each owner's sentence stays its own (`template`); only the lookup and the
//! listing are shared.

use super::refusal::Refusal;

/// How an owner prints the legal names; the spellings differ per owner and stay named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum List {
    /// `['a', 'b']`
    Brackets,
    /// `('a', 'b')`
    Parens,
    /// `a, b`
    Plain,
    /// `["a", "b"]`, Rust's `{:?}` of the names
    Debug,
}

impl List {
    pub fn render<S: AsRef<str>>(self, names: &[S]) -> String {
        let join = |quote: bool| {
            let items: Vec<String> = names
                .iter()
                .map(|n| {
                    let n = n.as_ref();
                    if quote {
                        format!("'{n}'")
                    } else {
                        n.to_owned()
                    }
                })
                .collect();
            items.join(", ")
        };
        match self {
            List::Brackets => format!("[{}]", join(true)),
            List::Parens => format!("({})", join(true)),
            List::Plain => join(false),
            List::Debug => format!(
                "[{}]",
                names
                    .iter()
                    .map(|n| format!("{:?}", n.as_ref()))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

/// The value `table` names `s`.
pub fn named<T: Copy>(table: &[(&str, T)], s: &str) -> Option<T> {
    table.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
}

enum Rows<T: 'static> {
    Pairs(&'static [(&'static str, T)]),
    /// `names[i]` stands for `values[i]`.
    Parallel(&'static [&'static str], &'static [T]),
}

/// The names of one enum and the sentence that refuses a name outside them.
pub struct Names<T: 'static> {
    rows: Rows<T>,
    template: &'static str,
    list: List,
}

impl<T: Copy + 'static> Names<T> {
    pub const fn pairs(
        table: &'static [(&'static str, T)],
        template: &'static str,
        list: List,
    ) -> Self {
        Names {
            rows: Rows::Pairs(table),
            template,
            list,
        }
    }

    pub const fn parallel(
        names: &'static [&'static str],
        values: &'static [T],
        template: &'static str,
        list: List,
    ) -> Self {
        assert!(names.len() == values.len());
        Names {
            rows: Rows::Parallel(names, values),
            template,
            list,
        }
    }

    pub fn names(&self) -> Vec<&'static str> {
        match &self.rows {
            Rows::Pairs(t) => t.iter().map(|(n, _)| *n).collect(),
            Rows::Parallel(n, _) => n.to_vec(),
        }
    }

    pub fn get(&self, s: &str) -> Option<T> {
        match &self.rows {
            Rows::Pairs(t) => named(t, s),
            Rows::Parallel(n, v) => n.iter().position(|&x| x == s).map(|i| v[i]),
        }
    }

    /// [`parse`](Self::parse) whose refusal starts with the dynamic `prefix` and a space.
    pub fn parse_after(&self, prefix: &str, s: &str) -> Result<T, Refusal> {
        self.get(s).ok_or_else(|| {
            let template = format!("{prefix} {}", self.template);
            Refusal::unknown(&template, s, &self.names(), self.list)
        })
    }

    pub fn parse(&self, s: &str) -> Result<T, Refusal> {
        self.get(s)
            .ok_or_else(|| Refusal::unknown(self.template, s, &self.names(), self.list))
    }
}

#[cfg(test)]
#[path = "names_tests.rs"]
mod tests;
