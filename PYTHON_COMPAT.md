# Python Compatibility Guide

## The Problem

Python **3.6.4** (your organisation's system Python) is **not compatible** with the
core libraries this project requires. This is a hard constraint imposed by the
libraries themselves — no amount of code changes can fix it.

| Library | Minimum Python | Why |
|---------|---------------|-----|
| `faster-whisper` | **3.9+** | Uses `typing` features and CTranslate2 bindings from 3.9 era |
| `kokoro-onnx` | **3.8+** | ONNX Runtime C extensions require 3.8+ ABI |
| `onnxruntime` | **3.8+** | C extension ABI incompatibility |
| `streamlit` | **3.8+** (current: **3.10+**) | Dropped 3.6 after v1.10 |
| `moviepy 1.0.3` | 3.6+ | ✅ Works |
| `pydub` | 3.6+ | ✅ Works |

**Target: Python 3.10** (safest balance of compatibility + performance)

---

## The Solution — WinPython (No Admin Rights Required)

WinPython is a **portable Python distribution for Windows** that does NOT require
administrator rights, does NOT modify the Windows registry, and can live entirely
in your user's Documents folder.

### Step 1 — Download WinPython 3.10

| Source | Link |
|--------|------|
| **GitHub Releases (official)** | https://github.com/winpython/winpython/releases |
| **SourceForge mirror** | https://sourceforge.net/projects/winpython/files/ |

What to download:
- Look for a folder named `WinPython_3.10` in the releases
- Pick **`Winpython64-3.10.X.X.exe`** (the `.exe` is a self-extracting archive, NOT a system installer)
- Recommended: the **"dot" or "slim" variant** if available (smaller, no bundled IDE)

### Step 2 — Extract (no admin needed)

1. Run the downloaded `.exe`
2. When asked for a destination, pick somewhere in your user profile:
   ```
   C:\Users\<YourName>\Documents\WinPython310\
   ```
3. Click Extract. Done. Nothing is written to the system.

### Step 3 — Open the WinPython Command Prompt

Inside the extracted folder you will find:
```
WinPython Command Prompt.exe
```
Double-click it. This opens a `cmd` window with Python 3.10 active.

### Step 4 — Verify

```cmd
python --version
# Should print: Python 3.10.x
```

### Step 5 — Navigate to the project and install requirements

```cmd
cd C:\Users\<YourName>\Desktop\acc-norm
pip install -r requirements.txt
```

### Step 6 — Run the app (always from WinPython Command Prompt)

```cmd
streamlit run app.py
```

---

## Alternative: Embeddable Python (Smallest Download)

If you cannot run `.exe` files at all, Python also ships an "embeddable" ZIP:

| Source | Link |
|--------|------|
| **python.org embeddable** | https://www.python.org/downloads/windows/ |

1. Download `python-3.10.X-embed-amd64.zip`
2. Extract anywhere in your user folder
3. Download `get-pip.py` from https://bootstrap.pypa.io/get-pip.py
4. Run: `python.exe get-pip.py`
5. Then use `python.exe -m pip install -r requirements.txt`

> ⚠️ The embeddable build requires a small `python310._pth` edit to enable pip.
> WinPython is much easier; use it if `.exe` files are allowed.

---

## Quick Decision Tree

```
Can you run .exe files in your user folder?
  YES → Use WinPython (easiest, step-by-step above)
  NO  → Use Embeddable Python + get-pip.py
  NO  → Ask IT to install Python 3.10 from the Microsoft Store
              (Microsoft Store apps do NOT require admin on Windows 10/11)
```

### Microsoft Store Option (Windows 10/11)

Open Microsoft Store and search for **"Python 3.10"** (published by Python Software Foundation).
Store apps install per-user with no admin rights on modern Windows.

---

## After Installing Python 3.10

Your system Python 3.6.4 remains completely untouched.
Always launch the app from the **WinPython Command Prompt** (or your chosen environment).

The project code itself has been written to be syntactically compatible with
Python 3.6 (no `dataclasses`, no `from __future__ import annotations`, no `str | Path`
union-type hints, no `capture_output=True`) so that if your organisation ever
upgrades, the code will parse correctly without modification.
