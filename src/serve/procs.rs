// SPDX-License-Identifier: AGPL-3.0-only
//! Child processes that die with THME. A llama-server or a tool job started by the engine must
//! not outlive it, even when THME is force-stopped (Task Manager, `Stop-Process`, a crash), where
//! no `Drop` runs. On Windows every child is put in one job object that kills its members when the
//! last handle to it closes, which the operating system does when THME exits for any reason.

use std::process::Child;

/// Starts a program without a console window. From the desktop app a console program such as
/// `llama-server` would otherwise open its own window and take the keyboard focus. Programs
/// with a real window (Blender, ComfyUI's browser tab) still show it.
#[cfg(windows)]
pub fn quiet(mut cmd: std::process::Command) -> std::process::Command {
    use std::os::windows::process::CommandExt;
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    cmd
}

#[cfg(not(windows))]
pub fn quiet(cmd: std::process::Command) -> std::process::Command {
    cmd
}

/// Puts the child under THME's life. Errors are ignored: the child still runs, only the
/// clean-up guarantee is lost.
#[cfg(windows)]
pub fn adopt(child: &Child) {
    use std::os::windows::io::AsRawHandle;
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    // the handle is kept for the life of the process: closing it is what ends the children
    static JOB: OnceLock<usize> = OnceLock::new();
    let job = *JOB.get_or_init(|| {
        // SAFETY: plain Win32 calls with a zeroed, correctly sized info struct.
        unsafe {
            let h = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(
                h,
                JobObjectExtendedLimitInformation,
                std::ptr::addr_of!(info).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            h as usize
        }
    });
    if job != 0 {
        // SAFETY: both handles are valid for the duration of the call.
        unsafe {
            AssignProcessToJobObject(job as HANDLE, child.as_raw_handle() as HANDLE);
        }
    }
}

/// shortcut: other systems rely on `Drop`; a parent-death signal (Linux `PR_SET_PDEATHSIG`) is
/// the upgrade when a clean-shutdown-only guarantee is not enough there.
#[cfg(not(windows))]
pub fn adopt(_child: &Child) {}

#[cfg(all(test, windows))]
mod tests {
    use std::process::{Command, Stdio};

    #[test]
    fn adopted_child_still_runs_and_can_be_waited_for() {
        let mut c = Command::new("cmd")
            .args(["/C", "exit 3"])
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        super::adopt(&c);
        assert_eq!(c.wait().unwrap().code(), Some(3));
    }
}
