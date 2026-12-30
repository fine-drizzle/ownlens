// OwnLens.exe: the Start-menu entry point of an installed copy.
//
// Environment ready (same rule as scripts/setup.ps1 Test-EnvReady: the first
// line of .venv\.lis-install-stamp ends with the SHA256 of requirements.txt
// and requirements.lock, and .venv\Scripts\pythonw.exe really is a GUI program)
// -> start the desktop window with pythonw: no console, nothing flashes.
// Otherwise (first launch after a failed or skipped setup, or an upgrade
// whose requirements changed) -> run setup.ps1 -Desktop in a visible console
// so the user can watch the install; it opens the window itself when done.
//
// Built by installer/build.ps1 with the csc.exe that ships with Windows
// (.NET Framework 4.x), so building needs no SDK.
using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Windows.Forms;

static class Launcher
{
    [STAThread]
    static int Main(string[] args)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string pythonw = Path.Combine(root, @".venv\Scripts\pythonw.exe");
        try
        {
            ProcessStartInfo psi;
            if (EnvReady(root, pythonw))
            {
                psi = new ProcessStartInfo(pythonw, "-m app.desktop_window" + Quote(args));
            }
            else
            {
                string powershell = Path.Combine(Environment.SystemDirectory,
                    @"WindowsPowerShell\v1.0\powershell.exe");
                string setup = Path.Combine(root, @"scripts\setup.ps1");
                psi = new ProcessStartInfo(powershell,
                    "-NoProfile -ExecutionPolicy Bypass -File \"" + setup + "\" -Desktop");
            }
            psi.WorkingDirectory = root;
            psi.UseShellExecute = false;
            Process.Start(psi);
            return 0;
        }
        catch (Exception e)
        {
            MessageBox.Show(StartErrorPrefix() + "\n\n" + e.Message,
                "OwnLens", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }

    static string StartErrorPrefix()
    {
        string name = CultureInfo.CurrentUICulture.Name.ToLowerInvariant();
        if (name == "zh-tw" || name == "zh-hk" || name == "zh-mo" || name.StartsWith("zh-hant"))
            return "OwnLens 無法啟動：";
        if (name == "zh-cn" || name == "zh-sg" || name == "zh-my" || name.StartsWith("zh-hans") || name == "zh")
            return "OwnLens 无法启动：";
        if (name.StartsWith("ja"))
            return "OwnLens を起動できませんでした：";
        return "OwnLens could not start:";
    }

    static bool EnvReady(string root, string pythonw)
    {
        string stamp = Path.Combine(root, @".venv\.lis-install-stamp");
        string requirements = Path.Combine(root, "requirements.txt");
        if (!File.Exists(pythonw) || !File.Exists(stamp) || !File.Exists(requirements))
            return false;
        // In uv 0.12, .venv's pythonw.exe is a console launcher; hand off to setup.ps1 to replace it with the GUI one (happens once).
        if (PeSubsystem(pythonw) != 2)
            return false;
        string first;
        using (var reader = new StreamReader(stamp, Encoding.UTF8, true))
            first = (reader.ReadLine() ?? "").Trim();
        // First line is "<schema>|<requirements.txt hash>|<requirements.lock hash>" (Get-ExpectedStamp);
        // schema lives only in setup.ps1, and the installer re-runs setup on upgrade to rewrite it.
        var expected = new StringBuilder();
        foreach (string name in new[] { "requirements.txt", "requirements.lock" })
        {
            string path = Path.Combine(root, name);
            if (File.Exists(path))
                expected.Append('|').Append(Sha256(path));
        }
        return first.EndsWith(expected.ToString(), StringComparison.OrdinalIgnoreCase);
    }

    static string Sha256(string path)
    {
        using (var sha = SHA256.Create())
        using (var file = File.OpenRead(path))
            return BitConverter.ToString(sha.ComputeHash(file)).Replace("-", "");
    }

    // 2 = Windows GUI, 3 = console (PE optional header Subsystem field).
    static int PeSubsystem(string exe)
    {
        try
        {
            byte[] b = File.ReadAllBytes(exe);
            if (b.Length < 0x40 || b[0] != 'M' || b[1] != 'Z')
                return 0;
            int pe = BitConverter.ToInt32(b, 0x3C);
            if (pe < 0 || pe + 24 + 70 > b.Length)
                return 0;
            if (b[pe] != 'P' || b[pe + 1] != 'E' || b[pe + 2] != 0 || b[pe + 3] != 0)
                return 0;
            return BitConverter.ToUInt16(b, pe + 24 + 68);
        }
        catch (IOException)
        {
            return 0;
        }
    }

    static string Quote(string[] args)
    {
        var sb = new StringBuilder();
        foreach (string a in args)
        {
            sb.Append(" \"");
            int bs = 0;
            foreach (char ch in a)
            {
                if (ch == '\\')
                {
                    bs++;
                }
                else if (ch == '"')
                {
                    sb.Append('\\', bs * 2 + 1).Append('"');
                    bs = 0;
                }
                else
                {
                    if (bs > 0) { sb.Append('\\', bs); bs = 0; }
                    sb.Append(ch);
                }
            }
            if (bs > 0) sb.Append('\\', bs * 2);
            sb.Append('"');
        }
        return sb.ToString();
    }
}
