"""Native Browse dialogs (zenity, kdialog, osascript, Windows, tkinter)
and the page heartbeat route.
"""
import os
import shutil
import subprocess
import sys
import threading
import time

from prisma.ui.app_instance import app


_DIALOG_LOCK = threading.Lock()
_HDF5_FILETYPES = (
    ('HDF5 files', '*.hdf5 *.h5'),
    ('All files', '*.*'),
)
_SIMLINE_FILETYPES = (
    ('Line-intensity files', '*.smli *.smlc'),
    ('All files', '*.*'),
)
_FITS_FILETYPES = (
    ('FITS files', '*.fits *.fit *.fts *.FITS'),
    ('All files', '*.*'),
)
_PATH_BROWSE = (
    {
        'button': 'btn-browse-dir',
        'input': 'dir-input',
        'title': 'Select the HDF5 model grid folder',
        'filetypes': _HDF5_FILETYPES,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-chem',
        'input': 'chem-dir-input',
        'title': 'Select the chemistry HDF5 grid folder',
        'filetypes': _HDF5_FILETYPES,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-simline',
        'input': 'simline-dir-input',
        'title': 'Select the line-intensity output folder',
        'filetypes': _SIMLINE_FILETYPES,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-overlay',
        'input': 'overlay-dir-input',
        'title': 'Select the overlay HDF5 grid folder',
        'filetypes': _HDF5_FILETYPES,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-chem-overlay',
        'input': 'chem-overlay-dir-input',
        'title': 'Select the overlay chemistry HDF5 grid folder',
        'filetypes': _HDF5_FILETYPES,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-simline-overlay',
        'input': 'simline-overlay-dir-input',
        'title': 'Select the overlay line-intensity output folder',
        'filetypes': _SIMLINE_FILETYPES,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-obs-fits',
        'input': 'obs-fits-path',
        'title': 'Select a FITS cube or CLASS MATRIX file',
        'filetypes': _FITS_FILETYPES,
        'keep': 'file',
        'mode': 'file',
    },
    {
        'button': 'btn-browse-cv-path',
        'input': 'cv-path',
        'title': 'Select any FITS cube in the folder you want to load',
        'filetypes': _FITS_FILETYPES,
        'keep': 'folder',
        'mode': 'file',
    },
    {
        'button': 'btn-browse-cv-ppv-ovl-path',
        'input': 'cv-ppv-ovl-path',
        'title': 'Pick any FITS cube in the folder to overlay from',
        'filetypes': _FITS_FILETYPES,
        'keep': 'folder',
        'mode': 'file',
    },
    {
        'button': 'btn-browse-fit-nh',
        'input': 'fit-nh-map',
        'title': 'Select the N_H column-density FITS map',
        'filetypes': _FITS_FILETYPES,
        'keep': 'file',
        'mode': 'file',
    },
    {
        'button': 'btn-browse-fit-output',
        'input': 'fit-output-dir',
        'title': 'Select the map-fit output folder',
        'filetypes': None,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-grid-fits',
        'input': 'grid-fits-dir',
        'title': 'Select the folder for the exported FITS slices',
        'filetypes': None,
        'keep': 'folder',
        'mode': 'directory',
    },
)
_LOAD_BROWSE = _PATH_BROWSE


def _dialog_start_dir(current):
    """Existing folder to open the native chooser in."""
    current = os.path.expanduser((current or '').strip())
    if current and os.path.isfile(current):
        current = os.path.dirname(os.path.abspath(current))
    elif current:
        current = os.path.abspath(current)
        while current and not os.path.isdir(current):
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
    if current and os.path.isdir(current):
        return current
    return os.path.expanduser('~')


def _load_source_from_pick(picked):
    """Map a chooser result to the path the Load fields expect.

    A picked model file uses its parent folder so the whole grid loads;
    a picked folder is kept as-is.
    """
    picked = os.path.abspath(os.path.expanduser((picked or '').strip()))
    if not picked:
        return ''
    if os.path.isfile(picked):
        return os.path.dirname(picked) or picked
    return picked


def _resolve_browse_path(picked, keep='folder'):
    """Turn a native-dialog result into the value written to a path field."""
    picked = os.path.abspath(os.path.expanduser((picked or '').strip()))
    if not picked:
        return ''
    if keep == 'folder':
        return _load_source_from_pick(picked)
    return picked


_DIALOG_PROCS = set()  # open Browse dialogs; closed together with the PRISMA window
_last_ping = [time.time()]  # last heartbeat from an open PRISMA page


@app.server.route('/_prisma_alive', methods=['POST'])
def _prisma_alive():
    """Heartbeat from assets/heartbeat.js; lets a menu-launched PRISMA quit with its tab."""
    _last_ping[0] = time.time()
    return '', 204


def _run_tracked(cmd, env=None):
    """``subprocess.run(cmd, capture_output=True, text=True)``, remembering the
    process while it runs so quitting PRISMA can close a dialog left open."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=env)
    _DIALOG_PROCS.add(proc)
    try:
        out, err = proc.communicate()
    finally:
        _DIALOG_PROCS.discard(proc)
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def _run_dialog(cmd, env=None, multiple=False):
    """Run a chooser. ``None`` = backend missing/crashed; ``''`` = cancelled.

    ``multiple`` keeps every output line (one path per line) instead of the first.
    """
    # Choosers are system binaries: a conda/venv LD_LIBRARY_PATH makes them
    # load the env's libs (e.g. libffi) and crash (issue #1).
    env = dict(os.environ if env is None else env)
    env.pop('LD_LIBRARY_PATH', None)
    env.pop('LD_PRELOAD', None)
    try:
        proc = _run_tracked(cmd, env=env)
    except OSError:
        return None
    if proc.returncode == 1:  # zenity / kdialog Cancel
        return ''
    if proc.returncode != 0:  # crash / loader error -> try the next backend
        print(f'PRISMA: {os.path.basename(cmd[0])} failed '
              f'(exit {proc.returncode}): {(proc.stderr or "").strip()[:200]}',
              file=sys.stderr)
        return None
    text = (proc.stdout or '').strip()
    if multiple:
        return text
    return text.splitlines()[0].strip() if text else ''


def _first_dialog(*factories):
    """Try backends until one is available. Empty string means cancel."""
    saw_backend = False
    for factory in factories:
        result = factory()
        if result is None:
            continue
        saw_backend = True
        return result
    if not saw_backend:
        print('PRISMA: could not open a system file window; paste the path instead.',
              file=sys.stderr)
    return ''


def _zenity_filters(filetypes):
    args = []
    for name, pat in filetypes or ():
        zen_pat = ' '.join(
            p if p != '*.*' else '*' for p in pat.split())
        args.extend(['--file-filter', f'{name} | {zen_pat}'])
    return args


def _pick_zenity_file(title, start_dir, filetypes, multiple=False):
    exe = shutil.which('zenity')
    if not exe:
        return None
    cmd = [exe, '--file-selection', '--title', title,
           '--filename', os.path.join(start_dir, '')]
    if multiple:
        cmd.extend(['--multiple', '--separator', '\n'])
    cmd.extend(_zenity_filters(filetypes))
    return _run_dialog(cmd, multiple=multiple)


def _pick_kdialog_file(title, start_dir, filetypes, multiple=False):
    exe = shutil.which('kdialog')
    if not exe:
        return None
    if filetypes:
        filt = '|'.join(f'{pat}|{name}' for name, pat in filetypes)
    else:
        filt = '*'
    extra = ['--multiple', '--separate-output'] if multiple else []
    return _run_dialog(
        [exe, '--title', title, '--getopenfilename', start_dir, filt, *extra],
        multiple=multiple)


def _pick_osascript_file(title, start_dir, filetypes, multiple=False):
    if sys.platform != 'darwin':
        return None
    if not shutil.which('osascript'):
        return None

    def q(s):
        return (s or '').replace('\\', '\\\\').replace('"', '\\"')

    multi = ' with multiple selections allowed' if multiple else ''
    script = (
        f'try\n'
        f'  set theFiles to choose file with prompt "{q(title)}" '
        f'default location POSIX file "{q(start_dir)}"{multi}\n'
        f'  if class of theFiles is not list then set theFiles to {{theFiles}}\n'
        f'  set out to ""\n'
        f'  repeat with f in theFiles\n'
        f'    set out to out & POSIX path of f & linefeed\n'
        f'  end repeat\n'
        f'  return out\n'
        f'on error\n'
        f'  return ""\n'
        f'end try'
    )
    result = _run_dialog(['osascript', '-e', script], multiple=multiple)
    return result if result is not None else None


def _pick_windows_file(title, start_dir, filetypes, multiple=False):
    if sys.platform != 'win32':
        return None
    parts = []
    for name, pat in filetypes or (('All files', '*.*'),):
        win_pat = ';'.join(pat.split())
        parts.append(f'{name} ({win_pat})|{win_pat}')
    env = os.environ.copy()
    env['PRISMA_DLG_TITLE'] = title
    env['PRISMA_DLG_DIR'] = start_dir
    env['PRISMA_DLG_FILTER'] = '|'.join(parts)
    ps = (
        'Add-Type -AssemblyName System.Windows.Forms | Out-Null\n'
        '$dlg = New-Object System.Windows.Forms.OpenFileDialog\n'
        '$dlg.Title = $env:PRISMA_DLG_TITLE\n'
        '$dlg.InitialDirectory = $env:PRISMA_DLG_DIR\n'
        '$dlg.Filter = $env:PRISMA_DLG_FILTER\n'
        '$dlg.RestoreDirectory = $true\n'
        '$dlg.CheckFileExists = $true\n'
        f'$dlg.Multiselect = ${str(bool(multiple)).lower()}\n'
        '[void][System.Windows.Forms.Application]::EnableVisualStyles()\n'
        'if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {\n'
        '    [Console]::Out.Write(($dlg.FileNames -join "`n"))\n'
        '}\n'
    )
    return _run_dialog(
        ['powershell', '-NoProfile', '-STA', '-Command', ps], env=env,
        multiple=multiple)


def _pick_tkinter(kind, title, start_dir, filetypes):
    """Chooser in a child process so Tk has its own main thread."""
    script = (
        'import sys\n'
        'from tkinter import Tk, filedialog\n'
        'root = Tk()\n'
        'root.withdraw()\n'
        'try:\n'
        '    root.wm_attributes("-topmost", True)\n'
        'except Exception:\n'
        '    pass\n'
        'try:\n'
        '    root.lift()\n'
        '    root.update()\n'
        'except Exception:\n'
        '    pass\n'
        'start, kind, title, raw = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]\n'
        'ft = []\n'
        'for part in raw.split(";;"):\n'
        '    if "|" in part:\n'
        '        name, pat = part.split("|", 1)\n'
        '        ft.append((name, pat))\n'
        'if kind == "file":\n'
        '    path = filedialog.askopenfilename(\n'
        '        title=title, initialdir=start or None,\n'
        '        filetypes=ft or [("All files", "*.*")])\n'
        'elif kind == "files":\n'
        '    path = "\\n".join(filedialog.askopenfilenames(\n'
        '        title=title, initialdir=start or None,\n'
        '        filetypes=ft or [("All files", "*.*")]))\n'
        'else:\n'
        '    path = filedialog.askdirectory(title=title, initialdir=start or None)\n'
        'try:\n'
        '    root.destroy()\n'
        'except Exception:\n'
        '    pass\n'
        'sys.stdout.write(path or "")\n'
    )
    encoded = ';;'.join(f'{name}|{pat}' for name, pat in (filetypes or ()))
    try:
        proc = _run_tracked(
            [sys.executable, '-c', script, start_dir or '', kind, title, encoded])
    except OSError:
        return None
    if proc.returncode != 0:
        err = (proc.stderr or '').lower()
        if 'display' in err or 'tclerror' in err:
            return None
        return ''
    return (proc.stdout or '').strip()


def _native_pick_file(title, start_dir, filetypes, multiple=False):
    """Open a native Open-file window. Returns a path or ``''`` if cancelled.

    With ``multiple`` the window allows several files and the result is one
    path per line (``''`` if cancelled).
    """
    start_dir = _dialog_start_dir(start_dir)
    tk_kind = 'files' if multiple else 'file'
    with _DIALOG_LOCK:
        if sys.platform == 'darwin':
            return _first_dialog(
                lambda: _pick_osascript_file(title, start_dir, filetypes, multiple),
                lambda: _pick_tkinter(tk_kind, title, start_dir, filetypes),
            )
        if sys.platform == 'win32':
            return _first_dialog(
                lambda: _pick_windows_file(title, start_dir, filetypes, multiple),
                lambda: _pick_tkinter(tk_kind, title, start_dir, filetypes),
            )
        return _first_dialog(
            lambda: _pick_zenity_file(title, start_dir, filetypes, multiple),
            lambda: _pick_kdialog_file(title, start_dir, filetypes, multiple),
            lambda: _pick_tkinter(tk_kind, title, start_dir, filetypes),
        )


def _pick_zenity_folder(title, start_dir):
    exe = shutil.which('zenity')
    if not exe:
        return None
    return _run_dialog([
        exe, '--file-selection', '--directory', '--title', title,
        '--filename', os.path.join(start_dir, ''),
    ])


def _pick_kdialog_folder(title, start_dir):
    exe = shutil.which('kdialog')
    if not exe:
        return None
    return _run_dialog(
        [exe, '--title', title, '--getexistingdirectory', start_dir])


def _pick_osascript_folder(title, start_dir):
    if sys.platform != 'darwin':
        return None
    if not shutil.which('osascript'):
        return None

    def q(s):
        return (s or '').replace('\\', '\\\\').replace('"', '\\"')

    script = (
        f'try\n'
        f'  set theFolder to choose folder with prompt "{q(title)}" '
        f'default location POSIX file "{q(start_dir)}"\n'
        f'  return POSIX path of theFolder\n'
        f'on error\n'
        f'  return ""\n'
        f'end try'
    )
    return _run_dialog(['osascript', '-e', script])


def _pick_windows_folder(title, start_dir):
    if sys.platform != 'win32':
        return None
    env = os.environ.copy()
    env['PRISMA_DLG_TITLE'] = title
    env['PRISMA_DLG_DIR'] = start_dir
    ps = (
        'Add-Type -AssemblyName System.Windows.Forms | Out-Null\n'
        '$dlg = New-Object System.Windows.Forms.FolderBrowserDialog\n'
        '$dlg.Description = $env:PRISMA_DLG_TITLE\n'
        '$dlg.SelectedPath = $env:PRISMA_DLG_DIR\n'
        '$dlg.ShowNewFolderButton = $true\n'
        '[void][System.Windows.Forms.Application]::EnableVisualStyles()\n'
        'if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {\n'
        '    [Console]::Out.Write($dlg.SelectedPath)\n'
        '}\n'
    )
    return _run_dialog(
        ['powershell', '-NoProfile', '-STA', '-Command', ps], env=env)


def _native_pick_folder(title, start_dir):
    """Open a native folder window. Returns a path or ``''`` if cancelled."""
    start_dir = _dialog_start_dir(start_dir)
    with _DIALOG_LOCK:
        if sys.platform == 'darwin':
            return _first_dialog(
                lambda: _pick_osascript_folder(title, start_dir),
                lambda: _pick_tkinter('directory', title, start_dir, None),
            )
        if sys.platform == 'win32':
            return _first_dialog(
                lambda: _pick_windows_folder(title, start_dir),
                lambda: _pick_tkinter('directory', title, start_dir, None),
            )
        return _first_dialog(
            lambda: _pick_zenity_folder(title, start_dir),
            lambda: _pick_kdialog_folder(title, start_dir),
            lambda: _pick_tkinter('directory', title, start_dir, None),
        )
