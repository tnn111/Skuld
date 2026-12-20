//! The leaderless gate's restart, run ahead. Skuld's model trains with the motif RBS model, and where the trained
//! mechanism model's leaderless gate is on it restarts the run with Prodigal's SD test (main.rs; the output records
//! such a run as rbs_model=sd-test). That restart does not depend on the motif run beyond Prodigal's training, which
//! both share, so with a thread to spare it starts as soon as that training is done and runs alongside the motif run's
//! start models. It holds back its messages until the gate decides, and waits for the decision before the existence
//! statistic (the rest of the run, with its messages and files); the motif run then either hands over to it or drops
//! it. The restart is the same run either way (outputs are identical); only the waiting changes. Where the gate stays
//! off the restart's work is lost (about a third more CPU time on such a genome, for a quarter less wall time where it
//! is on); it runs ahead only with 4 threads or more.

use std::sync::{Arc, Condvar, Mutex};

/// The gate's decision for a restart run ahead, and the messages it holds back meanwhile.
#[derive(Default)]
pub struct Ahead {
    state: Mutex<(Option<bool>, Vec<String>)>,
    decided: Condvar,
}

impl std::fmt::Debug for Ahead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Ahead")
    }
}

impl Ahead {
    /// A message of the restart: held back until the gate decides, then written (or dropped with the restart).
    pub fn say(&self, msg: String) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match st.0 {
            None => st.1.push(msg),
            Some(true) => eprintln!("{msg}"),
            Some(false) => {}
        }
    }

    /// Whether the gate dropped the restart.
    pub fn dropped(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).0 == Some(false)
    }

    /// Wait for the gate: true when the restart goes on.
    pub fn wait(&self) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.0.is_none() {
            st = self.decided.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.0 == Some(true)
    }

    fn decide(&self, go: bool) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.0.is_none() {
            st.0 = Some(go);
            let held = std::mem::take(&mut st.1);
            if go {
                for m in held {
                    eprintln!("{m}");
                }
            }
            self.decided.notify_all();
        }
    }
}

/// A restart run ahead: dropped (the restart stops at its next check) unless `go` hands the run over to it.
pub struct Restart {
    ahead: Arc<Ahead>,
    run: Option<std::thread::JoinHandle<()>>,
}

impl Restart {
    /// Start `run` on a thread of its own when one is spare; `run` is given the restart's handle to the decision.
    pub fn start(run: impl FnOnce(Arc<Ahead>) + Send + 'static) -> Option<Restart> {
        let ahead = Arc::new(Ahead::default());
        let a = ahead.clone();
        let run = crate::par::spawn(move || run(a))?;
        Some(Restart { ahead, run: Some(run) })
    }

    /// The gate is on: the restart goes on as the run (its held messages written now), and this waits for it to finish.
    pub fn go(mut self) {
        self.ahead.decide(true);
        if let Some(h) = self.run.take() {
            // this thread only waits from here: its share of the threads goes to the restart (otherwise everything
            // after the decision would run on one thread fewer)
            let _lent = crate::par::lend();
            if let Err(e) = h.join() {
                std::panic::resume_unwind(e);
            }
        }
    }
}

impl Drop for Restart {
    fn drop(&mut self) {
        self.ahead.decide(false);
    }
}
