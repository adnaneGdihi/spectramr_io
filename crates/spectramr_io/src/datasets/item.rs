//! One dataset item: a `sample::Subject` holding each image once, plus the names under which the
//! owner serves an image again. `order` is the owner's key order over both; `plain` names the
//! stamps served as Python values and `notes` carries the owner's warnings.

use super::super::core::error::Result;
use super::super::sample::subject::Entry;
use super::super::sample::{Image, Subject};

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
    /// Stamps the owner serves as plain Python values, not tensors.
    pub plain: Vec<String>,
    /// What the owner logs while building the item, for the Python class to log.
    pub notes: Vec<String>,
}

impl Item {
    /// The bytes of the item's images and arrays (stamps and names not counted).
    pub fn nbytes(&self) -> u64 {
        let s = &self.subject;
        s.keys()
            .filter_map(|k| match s.get(k)? {
                Entry::Image(img) => Some(img.data().nbytes() as u64),
                Entry::Array { data, .. } => Some(data.nbytes() as u64),
                Entry::Meta(_) => None,
            })
            .sum()
    }

    /// This item with every array zero-filled (`Array::zeros_like`) and everything else as held:
    /// the skeleton the device item tier serves a hole from. The subject's stage history is not
    /// kept; the item's hand-off to Python drops it too.
    pub fn hollow(&self) -> Result<Item> {
        let mut entries = Vec::new();
        for k in self.subject.keys() {
            let e = match self.subject.get(k).expect("a listed key") {
                Entry::Image(img) => {
                    let data = img.data().zeros_like()?;
                    let mut h = Image::held(data, *img.affine(), img.kind, img.domain)?;
                    h.meta = img.meta.clone();
                    Entry::Image(h)
                }
                Entry::Array { data, bool } => Entry::Array {
                    data: data.zeros_like()?,
                    bool: *bool,
                },
                Entry::Meta(m) => Entry::Meta(m.clone()),
            };
            entries.push((k.to_string(), e));
        }
        Ok(Item {
            subject: Subject::fields(entries),
            links: self.links.clone(),
            order: self.order.clone(),
            plain: self.plain.clone(),
            notes: self.notes.clone(),
        })
    }
}
