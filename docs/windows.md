# Install Strut on Windows

Strut runs in Ubuntu through Windows Subsystem for Linux (WSL 2). You'll need an x86-64 processor with AVX2 support. Once setup is complete, start Strut from Ubuntu and open its GUI in your Windows browser.

## 1. Set up Ubuntu with WSL 2

If you already have Ubuntu in WSL, skip to the version check below. Otherwise, open the Start menu, search for **PowerShell**, choose **Run as administrator** and run this command.

```powershell
wsl --install -d Ubuntu
```

Restart Windows when prompted, then open **Ubuntu** from the Start menu. If Ubuntu is missing, see [Microsoft's WSL installation guide](https://learn.microsoft.com/en-us/windows/wsl/install). On the first launch, choose a Linux username and password. You'll use this password when Ubuntu asks you to confirm a `sudo` command.

In **PowerShell**, check that the `VERSION` column for Ubuntu shows `2`.

```powershell
wsl --list --verbose
```

If it shows `1`, run `wsl --set-version Ubuntu 2` in PowerShell. Use the exact distribution name shown in the list if it differs from `Ubuntu`.

Run the remaining commands in **Ubuntu**. The first CPU check should print `x86_64`, and the second should print `avx2`.

```bash
uname -m
grep -m1 -ow avx2 /proc/cpuinfo
```

## 2. Install uv and Strut

In **Ubuntu**, install [uv](https://docs.astral.sh/uv/getting-started/installation/). It downloads Python for you if needed.

```bash
sudo apt update
sudo apt install -y curl
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close and reopen Ubuntu so it picks up the `uv` command, then install Strut.

```bash
uv tool install strut-fea
```

## 3. Open the GUI

In **Ubuntu**, start Strut.

```bash
strut gui
```

Copy the local URL it prints into your Windows browser. Keep Ubuntu open while you use the GUI. To stop Strut, press Ctrl+C in Ubuntu.

To browse model files on your Windows `C:` drive, look under `/mnt/c` in Ubuntu. You can start the GUI in a specific folder with `--root`. Replace `YourName` with the name of your Windows user folder.

```bash
strut gui --root "/mnt/c/Users/YourName/Documents"
```

To see the current Ubuntu folder in Windows File Explorer, run `explorer.exe .` in Ubuntu.

See the [Strut GUI guide](../gui/README.md) for more ways to work with models. The [Strut playground](https://github.com/NathanaelRea/strut-playground) has example models and side-by-side comparisons with OpenSees.
