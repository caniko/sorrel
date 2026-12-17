//! Recording-relative input. Keep the integer display position independent
//! of egui's plot coordinates and the editable text independent of history.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cursor {
    pub tick: u64,
    pub channel: u32,
}

impl Cursor {
    /// A position inside the plot, including its right and bottom edges.
    /// Only window-relative offsets may pass through floating point.
    pub fn from_plot((start, len): (u64, u32), channels: u32, flip: bool, x: f64, y: f64) -> Self {
        let col = ((x * f64::from(len)) as u32).min(len - 1);
        let row = ((y * f64::from(channels)) as u32).min(channels - 1);
        Self {
            tick: start + u64::from(col),
            channel: if flip { channels - 1 - row } else { row },
        }
    }

    pub fn visible(self, (start, len): (u64, u32)) -> bool {
        self.tick >= start && self.tick - start < u64::from(len)
    }
}

#[derive(Default)]
pub(super) struct Draft {
    base: String,
    pub text: String,
    pub conflict: bool,
}

impl Draft {
    pub fn changed(&self) -> bool {
        self.text != self.base
    }

    /// A clean editor follows undo/redo and external writes. A draft can be
    /// acknowledged by a commit of exactly its text, never an unrelated edit.
    pub fn sync(&mut self, latest: &str) {
        self.conflict = self.changed() && self.text != latest && self.base != latest;
        if !self.conflict && self.base != latest {
            latest.clone_into(&mut self.base);
            latest.clone_into(&mut self.text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn janus_cursor_uses_half_open_ticks_even_above_float_precision() {
        let start = (1_u64 << 55) + 1;
        let window = (start, 10);
        let at = |x, y| Cursor::from_plot(window, 3, true, x, y);
        assert_eq!(
            at(0.0, 0.0),
            Cursor {
                tick: start,
                channel: 2
            }
        );
        assert_eq!(
            at(0.499, 0.5),
            Cursor {
                tick: start + 4,
                channel: 1
            }
        );
        assert_eq!(
            at(0.5, 0.5),
            Cursor {
                tick: start + 5,
                channel: 1
            }
        );
        let end = at(1.0, 1.0);
        assert_eq!(
            end,
            Cursor {
                tick: start + 9,
                channel: 0
            }
        );
        assert!(end.visible(window));
        assert!(!end.visible((start, 9)));
        assert!(!end.visible((start + 10, 1)));
        assert_eq!(
            Cursor::from_plot((8192, 1), 3, false, 1.0, 1.0),
            Cursor {
                tick: 8192,
                channel: 2
            }
        );
    }

    #[test]
    fn janus_draft_survives_other_edits_and_tracks_its_own_commit_and_undo() {
        let mut draft = Draft::default();
        draft.sync("original");
        draft.text = "  first\nsecond  ".into();
        draft.sync("original");
        assert!(draft.changed() && !draft.conflict);
        draft.sync("concurrent change");
        assert!(draft.conflict);
        assert_eq!(draft.text, "  first\nsecond  ");
        draft.sync("original");
        assert!(draft.changed() && !draft.conflict);
        draft.sync("  first\nsecond  ");
        assert!(!draft.changed());
        draft.sync("original");
        assert_eq!(draft.text, "original");
        draft.sync("  first\nsecond  ");
        assert_eq!(draft.text, "  first\nsecond  ");
    }
}
