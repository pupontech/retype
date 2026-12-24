//! Send corrections directly to a lazy UI process. No word text in argv or files.
use serde::{Deserialize, Serialize};
use std::io::{self, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Sender};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Popup {
    pub kind: String,
    pub from: String,
    pub to: String,
    pub total: u64,
}

pub(crate) fn ui_command() -> io::Result<Command> {
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.arg("ui");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    Ok(cmd)
}

#[derive(Default)]
pub struct Publisher(Option<Sender<Popup>>);

impl Publisher {
    pub fn show(&mut self, popup: Popup) {
        let sender = self.0.get_or_insert_with(|| {
            let (tx, rx) = mpsc::channel::<Popup>();
            std::thread::spawn(move || {
                let mut child: Option<Child> = None;
                while let Ok(first) = rx.recv() {
                    let event = rx.try_iter().last().unwrap_or(first);
                    if let Some(process) = &mut child {
                        if process.try_wait().ok().flatten().is_some() {
                            child = None;
                        }
                    }
                    if child.is_none() {
                        match ui_command()
                            .and_then(|mut cmd| cmd.arg("--popup").stdin(Stdio::piped()).spawn())
                        {
                            Ok(process) => child = Some(process),
                            Err(err) => {
                                eprintln!("[WARN] Cannot show correction: {err}");
                                continue;
                            }
                        }
                    }
                    let input = child.as_mut().unwrap().stdin.as_mut().unwrap();
                    if writeln!(input, "{}", serde_json::to_string(&event).unwrap()).is_err() {
                        let _ = child.take().unwrap().wait();
                    }
                }
                if let Some(mut process) = child {
                    let _ = process.wait();
                }
            });
            tx
        });
        let _ = sender.send(popup);
    }

    pub fn close(&mut self) {
        self.0 = None;
    }
}
