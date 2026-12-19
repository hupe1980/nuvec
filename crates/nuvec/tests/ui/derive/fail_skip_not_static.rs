use nuvec::{Array, Tree};

#[derive(Clone, Tree)]
struct Bad<Host: Clone> {
    a: Array,
    #[tree(skip)]
    host: Host,
}

fn check<Host: Clone + 'static>() {
    fn needs_tree<T: Tree>() {}
    needs_tree::<Bad<Host>>();
}

fn main() {}
