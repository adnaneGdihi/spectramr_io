//! One dataset item: a `sample::Subject` holding each image once, plus the names under which the
//! owner serves an image again. `order` is the owner's key order over both.

use super::super::sample::Subject;

/// `name` serves image `of` again: as the same image object (`same_object`, the owner's
/// `input` alias) or as a new image over the same tensor (its `target = ScalarImage(t)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Link {
    pub name: String,
    pub of: String,
    pub same_object: bool,
}

impl Link {
    pub fn same(name: &str, of: &str) -> Link {
        Link {
            name: name.into(),
            of: of.into(),
            same_object: true,
        }
    }

    pub fn shared(name: &str, of: &str) -> Link {
        Link {
            name: name.into(),
            of: of.into(),
            same_object: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Item {
    pub subject: Subject<'static>,
    pub links: Vec<Link>,
    pub order: Vec<String>,
}
