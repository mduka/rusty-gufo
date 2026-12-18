//! Identifiers, component geometry and positions (`src/cache/types.hpp`).

pub type Token = u32;
pub type Rows = u64;

/// Internal component handle, never a model pointer or user-provided label.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComponentId(pub u32);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotId(pub u64);

/// A live source: a slot and the generation its rows belong to.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BorrowedLocation {
    pub slot: SlotId,
    pub generation: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ComponentKind {
    #[default]
    AppendRows,
    PrivateState,
    /// Append rows of which a continuation reads only the last `window_rows`
    /// (sliding-window attention). A checkpoint at n keeps the chunks from the
    /// one containing row n - window_rows, so earlier chunks can be released.
    WindowRows,
}

impl ComponentKind {
    pub const fn has_rows(self) -> bool {
        matches!(self, Self::AppendRows | Self::WindowRows)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ComponentDescriptor {
    pub id: ComponentId,
    pub layout_version: u32,
    pub kind: ComponentKind,
    pub row_bytes: usize,
    pub rows_per_chunk: Rows,
    pub state_bytes: usize,
    /// `WindowRows` only: trailing rows a continuation reads; zero otherwise.
    pub window_rows: Rows,
}

impl ComponentDescriptor {
    pub const fn append(
        id: u32,
        layout_version: u32,
        row_bytes: usize,
        rows_per_chunk: Rows,
    ) -> Self {
        Self {
            id: ComponentId(id),
            layout_version,
            kind: ComponentKind::AppendRows,
            row_bytes,
            rows_per_chunk,
            state_bytes: 0,
            window_rows: 0,
        }
    }

    pub const fn private(id: u32, layout_version: u32, state_bytes: usize) -> Self {
        Self {
            id: ComponentId(id),
            layout_version,
            kind: ComponentKind::PrivateState,
            row_bytes: 0,
            rows_per_chunk: 0,
            state_bytes,
            window_rows: 0,
        }
    }

    pub const fn window(
        id: u32,
        layout_version: u32,
        row_bytes: usize,
        rows_per_chunk: Rows,
        window_rows: Rows,
    ) -> Self {
        Self {
            id: ComponentId(id),
            layout_version,
            kind: ComponentKind::WindowRows,
            row_bytes,
            rows_per_chunk,
            state_bytes: 0,
            window_rows,
        }
    }
}

/// True for append and window components.
pub const fn has_rows(kind: ComponentKind) -> bool {
    kind.has_rows()
}

/// First row a continuation from `rows` valid rows still reads.
pub const fn window_first_row(d: &ComponentDescriptor, rows: Rows) -> Rows {
    if matches!(d.kind, ComponentKind::WindowRows) && rows > d.window_rows {
        rows - d.window_rows
    } else {
        0
    }
}

/// First row of the first chunk a checkpoint at `rows` retains.
pub const fn first_chunk_row(d: &ComponentDescriptor, rows: Rows) -> Rows {
    let first = window_first_row(d, rows);
    if d.rows_per_chunk != 0 { first - first % d.rows_per_chunk } else { 0 }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ComponentPosition {
    pub id: ComponentId,
    /// Append components count their own rows, not target prompt tokens.
    /// Private components report their exact logical execution boundary.
    pub valid_rows: Rows,
}

impl ComponentPosition {
    pub const fn new(id: u32, valid_rows: Rows) -> Self {
        Self { id: ComponentId(id), valid_rows }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Capabilities {
    /// False explicitly describes models with no token-prefix continuation.
    pub continuation: bool,
    pub persistent_encoding: bool,
    /// [`crate::Adapter::begin_shared_restore`] can take rows from the
    /// storage a resident checkpoint keeps them in; the cache then tells it
    /// where they are, and keeps the rows of its captures in the session's
    /// pages where it can (Gufo #1308).
    pub shared_restore: bool,
    /// Optional grid captures end where [`crate::Adapter::plan_prefill`]'s
    /// passes end, or halfway through a pass of 8192 rows or more: the model
    /// cannot stop inside a pass, so each capture there costs a pass of its
    /// own (Loom: one device epoch per pass; Gufo #2089).
    pub grid_on_pass_ends: bool,
}
