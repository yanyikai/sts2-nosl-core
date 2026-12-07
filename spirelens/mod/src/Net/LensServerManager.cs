using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using Microsoft.Win32.SafeHandles;

namespace SpireLens.Net;

/// <summary>
/// Auto-starts the bundled local Python SpireLens server via start_server.ps1 (Windows) or
/// start_server.sh (macOS/Linux), providing zero-config portable Python + PyTorch auto-bootstrap
/// for Steam Workshop subscribers.
///
/// Safety guarantees:
/// - Never blocks the Godot main thread (runs strictly on a background monitor thread).
/// - If an external SpireLens server is already listening on ServerHost:ServerPort, attaches passively.
/// - Binds the spawned process tree to a Windows Job Object (KILL_ON_JOB_CLOSE) and passes
///   --parent-pid so closing the game always shuts the sidecar down cleanly.
/// - Parses [SL_STAGE] / [SL_PROGRESS] markers into live HUD status text and writes a full
///   diagnostic log to %LOCALAPPDATA%\SpireLens\server_bootstrap.log.
/// </summary>
public sealed class LensServerManager : IDisposable
{
    private const int JobObjectExtendedLimitInformation = 9;
    private const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000;

    private const uint HANDLE_FLAG_INHERIT = 0x00000001;
    private const uint GENERIC_READ = 0x80000000;
    private const uint FILE_SHARE_READ = 0x00000001;
    private const uint FILE_SHARE_WRITE = 0x00000002;
    private const uint OPEN_EXISTING = 3;
    private const uint FILE_ATTRIBUTE_NORMAL = 0x00000080;
    private const int STARTF_USESTDHANDLES = 0x00000100;
    private const uint CREATE_SUSPENDED = 0x00000004;
    private const uint CREATE_UNICODE_ENVIRONMENT = 0x00000400;
    private const uint EXTENDED_STARTUPINFO_PRESENT = 0x00080000;
    private const uint CREATE_NO_WINDOW = 0x08000000;
    private const int PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002;
    private const uint INFINITE = 0xFFFFFFFF;
    private static readonly IntPtr INVALID_HANDLE_VALUE = new IntPtr(-1);

    [StructLayout(LayoutKind.Sequential)]
    private struct SECURITY_ATTRIBUTES
    {
        public int nLength;
        public IntPtr lpSecurityDescriptor;
        public int bInheritHandle;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct STARTUPINFO
    {
        public int cb;
        public string? lpReserved;
        public string? lpDesktop;
        public string? lpTitle;
        public int dwX;
        public int dwY;
        public int dwXSize;
        public int dwYSize;
        public int dwXCountChars;
        public int dwYCountChars;
        public int dwFillAttribute;
        public int dwFlags;
        public short wShowWindow;
        public short cbReserved2;
        public IntPtr lpReserved2;
        public IntPtr hStdInput;
        public IntPtr hStdOutput;
        public IntPtr hStdError;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct STARTUPINFOEX
    {
        public STARTUPINFO StartupInfo;
        public IntPtr lpAttributeList;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PROCESS_INFORMATION
    {
        public IntPtr hProcess;
        public IntPtr hThread;
        public int dwProcessId;
        public int dwThreadId;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct JOBOBJECT_BASIC_LIMIT_INFORMATION
    {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize;
        public UIntPtr MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct IO_COUNTERS
    {
        public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount;
        public ulong ReadTransferCount, WriteTransferCount, OtherTransferCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    {
        public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
        public IO_COUNTERS IoInfo;
        public UIntPtr ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemoryUsed, PeakJobMemoryUsed;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr CreateJobObjectW(IntPtr lpJobAttributes, string? lpName);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetInformationJobObject(IntPtr hJob, int infoClass, ref JOBOBJECT_EXTENDED_LIMIT_INFORMATION info, uint length);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CloseHandle(IntPtr hObject);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CreatePipe(out IntPtr hReadPipe, out IntPtr hWritePipe, IntPtr lpPipeAttributes, uint nSize);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetHandleInformation(IntPtr hObject, uint dwMask, uint dwFlags);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr CreateFileW(
        string lpFileName, uint dwDesiredAccess, uint dwShareMode,
        ref SECURITY_ATTRIBUTES lpSecurityAttributes, uint dwCreationDisposition,
        uint dwFlagsAndAttributes, IntPtr hTemplateFile);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool InitializeProcThreadAttributeList(
        IntPtr lpAttributeList, int dwAttributeCount, int dwFlags, ref IntPtr lpSize);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool UpdateProcThreadAttribute(
        IntPtr lpAttributeList, uint dwFlags, IntPtr attribute,
        IntPtr lpValue, IntPtr cbSize, IntPtr lpPreviousValue, IntPtr lpReturnSize);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern void DeleteProcThreadAttributeList(IntPtr lpAttributeList);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CreateProcessW(
        string? lpApplicationName, StringBuilder lpCommandLine,
        IntPtr lpProcessAttributes, IntPtr lpThreadAttributes,
        [MarshalAs(UnmanagedType.Bool)] bool bInheritHandles, uint dwCreationFlags,
        IntPtr lpEnvironment, string? lpCurrentDirectory,
        ref STARTUPINFOEX lpStartupInfo, out PROCESS_INFORMATION lpProcessInformation);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint ResumeThread(IntPtr hThread);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint WaitForSingleObject(IntPtr hHandle, uint dwMilliseconds);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetExitCodeProcess(IntPtr hProcess, out uint lpExitCode);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool TerminateProcess(IntPtr hProcess, uint uExitCode);

    private readonly Config _cfg;
    private readonly string _modDir;
    private readonly string _dataDir;
    private readonly object _lock = new object();
    private readonly AutoResetEvent _wake = new AutoResetEvent(false);

    private Process? _proc;
    private IntPtr _childHandle = IntPtr.Zero;
    private int _childPid;
    private StreamWriter? _bootLog;
    private IntPtr _jobHandle = IntPtr.Zero;
    private bool _jobInitAttempted;
    private volatile bool _stopped;
    private int _crashCount;

    public volatile string StatusText = "正在启动本地服务...";
    public volatile string DetailText = "正在准备本地可解释推理服务...";
    public volatile bool IsBootstrapping;
    public volatile bool HasFailed;
    public string BootstrapLogPath { get; }

    public LensServerManager(Config cfg, string modDir, string dataDir)
    {
        _cfg = cfg;
        _modDir = modDir;
        _dataDir = dataDir;
        BootstrapLogPath = Path.Combine(dataDir, "server_bootstrap.log");
    }

    public void Start()
    {
        if (!_cfg.AutoManageServer)
        {
            StatusText = "等待外部服务...";
            DetailText = $"已关闭自动托管服务（AutoManageServer=false），正在连接 {_cfg.ServerHost}:{_cfg.ServerPort}...";
            Log.Info("LensServerManager: AutoManageServer=false (expecting external server)");
            return;
        }
        Thread t = new Thread(MonitorLoop) { IsBackground = true, Name = "SpireLens.srv" };
        t.Start();
    }

    private void MonitorLoop()
    {
        while (!_stopped)
        {
            try
            {
                if (!IsLoopbackHost(_cfg.ServerHost))
                {
                    StatusText = "连接远端服务...";
                    DetailText = $"目标服务位于非本机地址 {_cfg.ServerHost}:{_cfg.ServerPort}，跳过本地自动拉起。";
                    _wake.WaitOne(5000);
                    continue;
                }

                if (IsPortListening(_cfg.ServerHost, _cfg.ServerPort))
                {
                    StatusText = "已检测到本地服务";
                    DetailText = "";
                    IsBootstrapping = false;
                    HasFailed = false;
                    _crashCount = 0;
                    _wake.WaitOne(10000);
                    continue;
                }

                string serverDir = Path.Combine(_modDir, "server");
                string serverPy = Path.Combine(serverDir, "spirelens_server.py");
                if (!File.Exists(serverPy))
                {
                    StatusText = "缺少服务端文件";
                    DetailText = $"未找到服务端脚本：{serverPy}，请尝试重新订阅或校验创意工坊文件。";
                    HasFailed = true;
                    Log.Warn($"LensServerManager: server script missing at {serverPy}");
                    _wake.WaitOne(10000);
                    continue;
                }

                string radarCkpt = ResolveRadarWeights();
                if (string.IsNullOrEmpty(radarCkpt) || !File.Exists(radarCkpt))
                {
                    StatusText = "缺少 RadarNet 权重";
                    DetailText = $"未找到独立 RadarNet 权重（{radarCkpt}），请确认 Mod 文件完整。";
                    HasFailed = true;
                    Log.Warn($"LensServerManager: RadarNet weights missing at {radarCkpt}");
                    _wake.WaitOne(10000);
                    continue;
                }

                string lastStage = RunManagedProcess(serverDir, radarCkpt);
                if (_stopped) break;

                if (lastStage is "NO_PYTHON" or "INSTALL_FAILED" or "NO_MODELS"
                    or "AUTO_DISABLED" or "UNSUPPORTED_PLATFORM" or "MISSING_VCREDIST"
                    or "LOW_DISK_SPACE" or "BAD_EXPLICIT_PYTHON")
                {
                    HasFailed = true;
                    IsBootstrapping = false;
                    // Hold until game exit rather than looping downloads endlessly.
                    _wake.WaitOne(30000);
                    continue;
                }

                if (IsPortListening(_cfg.ServerHost, _cfg.ServerPort))
                {
                    _crashCount = 0;
                    _wake.WaitOne(10000);
                    continue;
                }

                _crashCount++;
                if (_crashCount <= 2)
                {
                    StatusText = $"本地服务重连中 ({_crashCount}/2)...";
                    DetailText = $"本地服务意外退出，3 秒后自动重试（日志：{BootstrapLogPath}）。";
                    Log.Warn($"LensServerManager: process exited unexpectedly (attempt {_crashCount}/2); retrying in 3s");
                    _wake.WaitOne(3000);
                }
                else
                {
                    HasFailed = true;
                    IsBootstrapping = false;
                    StatusText = "本地服务启动失败";
                    DetailText = $"本地推理服务连续退出，已暂停重试。\n请查看日志：{BootstrapLogPath}";
                    Log.Error("LensServerManager: stopped after repeated exits");
                    _wake.WaitOne(30000);
                }
            }
            catch (Exception ex)
            {
                Log.Error($"LensServerManager monitor error: {ex.Message}");
                StatusText = "本地服务异常";
                DetailText = $"启动本地服务异常：{ex.Message}";
                _wake.WaitOne(5000);
            }
        }
    }

    private string RunManagedProcess(string serverDir, string radarCkpt)
    {
        string vocabDir = Path.Combine(_modDir, "vocab");
        ProcessStartInfo? psi = BuildStartInfo(serverDir, vocabDir, radarCkpt, System.Environment.ProcessId);
        if (psi == null)
        {
            return "INSTALL_FAILED";
        }

        string lastStage = "";
        string lastErrLine = "";
        HasFailed = false;
        IsBootstrapping = true;
        StatusText = "正在初始化本地服务...";
        DetailText = "正在检测本机 Python 环境并加载 RadarNet v2.2（全六职业独立权重；首次启动若需自动安装依赖约耗时 1~3 分钟，完成后下次秒开）...";

        OpenBootstrapLog();
        WriteBootstrapLog($"=== SpireLens {Entry.Version} server start ({DateTime.Now:yyyy-MM-dd HH:mm:ss}) ===");
        WriteBootstrapLog($"ModDir={_modDir}");
        WriteBootstrapLog($"DataDir={_dataDir}");
        WriteBootstrapLog($"Target={_cfg.ServerHost}:{_cfg.ServerPort} Device={_cfg.Device} Threads={_cfg.CpuThreads}");

        void HandleLine(string? line, bool isErr)
        {
            if (string.IsNullOrWhiteSpace(line)) return;
            string trimmed = line.Trim();
            WriteBootstrapLog((isErr ? "[err] " : "[out] ") + trimmed);

            if (trimmed.StartsWith("[SL_STAGE]", StringComparison.Ordinal))
            {
                string stage = trimmed.Substring("[SL_STAGE]".Length).Trim();
                lastStage = stage;
                ApplyStage(stage);
                Log.Info("[srv] " + trimmed);
                return;
            }
            if (trimmed.StartsWith("[SL_PROGRESS]", StringComparison.Ordinal))
            {
                string msg = trimmed.Substring("[SL_PROGRESS]".Length).Trim();
                ApplyProgress(msg);
                return;
            }

            if (isErr)
            {
                lastErrLine = trimmed;
                Log.Warn("[srv] " + trimmed);
            }
            else if (trimmed.StartsWith("[SpireLens]", StringComparison.Ordinal))
            {
                Log.Info("[srv] " + trimmed);
            }
        }

        if (OperatingSystem.IsWindows())
        {
            return RunManagedProcessWindows(psi, HandleLine, () => lastStage, () => lastErrLine);
        }

        Process? p = null;
        try
        {
            lock (_lock)
            {
                if (_stopped) return "";
                p = Process.Start(psi);
                if (p == null)
                {
                    StatusText = "无法拉起启动脚本";
                    DetailText = "操作系统未能创建本地服务子进程。";
                    return "INSTALL_FAILED";
                }
                _proc = p;
                BindToJobObjectLocked(p);
            }

            Log.Info($"LensServerManager: launched pid={p.Id} ({psi.FileName})");

            p.OutputDataReceived += (_, e) => HandleLine(e.Data, isErr: false);
            p.ErrorDataReceived += (_, e) => HandleLine(e.Data, isErr: true);
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            p.WaitForExit();
            p.WaitForExit(500);

            int exitCode = 0;
            try { exitCode = p.ExitCode; } catch { }
            WriteBootstrapLog($"=== Process exited with code {exitCode}, lastStage={lastStage} ===");

            if (!_stopped && exitCode != 0 && string.IsNullOrEmpty(lastStage))
            {
                if (!string.IsNullOrEmpty(lastErrLine))
                {
                    DetailText = $"本地服务退出（code={exitCode}）：{lastErrLine}\n日志：{BootstrapLogPath}";
                }
            }
        }
        catch (Exception ex)
        {
            WriteBootstrapLog($"[exception] {ex}");
            Log.Error($"LensServerManager start failed: {ex.Message}");
            StatusText = "启动脚本执行失败";
            DetailText = $"启动脚本执行异常：{ex.Message}\n日志：{BootstrapLogPath}";
            return "INSTALL_FAILED";
        }
        finally
        {
            lock (_lock)
            {
                if (ReferenceEquals(_proc, p))
                {
                    _proc = null;
                }
            }
            try { p?.Dispose(); } catch { }
            CloseBootstrapLog();
        }
        return lastStage;
    }

    /// <summary>
    /// Windows-specific process launcher using CreateProcessW + EXTENDED_STARTUPINFO_PRESENT +
    /// PROC_THREAD_ATTRIBUTE_HANDLE_LIST so ONLY the 3 explicit stdio handles (NUL stdin,
    /// stdout pipe write end, stderr pipe write end) are inherited by powershell.exe / python.exe.
    /// This prevents .NET Process.Start's unconditional bInheritHandles=TRUE from leaking
    /// Godot FileAccess save-file handles (current_run.save, progress.save, etc.) into long-lived
    /// child processes, which on Windows NTFS blocks SaveManager rename/delete operations.
    /// </summary>
    private string RunManagedProcessWindows(
        ProcessStartInfo psi,
        Action<string?, bool> handleLine,
        Func<string> getLastStage,
        Func<string> getLastErrLine)
    {
        IntPtr hStdoutRead = IntPtr.Zero;
        IntPtr hStdoutWrite = IntPtr.Zero;
        IntPtr hStderrRead = IntPtr.Zero;
        IntPtr hStderrWrite = IntPtr.Zero;
        IntPtr hStdinNull = INVALID_HANDLE_VALUE;
        IntPtr attrList = IntPtr.Zero;
        bool attrListInitialized = false;
        IntPtr handleListMem = IntPtr.Zero;
        IntPtr envBlockMem = IntPtr.Zero;
        IntPtr hProcess = IntPtr.Zero;
        IntPtr hThread = IntPtr.Zero;
        int pid = 0;

        try
        {
            // Create pipes with default non-inheritable security attributes, then mark ONLY the child write ends inheritable.
            if (!CreatePipe(out hStdoutRead, out hStdoutWrite, IntPtr.Zero, 0))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "CreatePipe(stdout) failed");
            if (!SetHandleInformation(hStdoutWrite, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "SetHandleInformation(stdout) failed");

            if (!CreatePipe(out hStderrRead, out hStderrWrite, IntPtr.Zero, 0))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "CreatePipe(stderr) failed");
            if (!SetHandleInformation(hStderrWrite, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "SetHandleInformation(stderr) failed");

            var saInherit = new SECURITY_ATTRIBUTES
            {
                nLength = Marshal.SizeOf<SECURITY_ATTRIBUTES>(),
                lpSecurityDescriptor = IntPtr.Zero,
                bInheritHandle = 1,
            };
            hStdinNull = CreateFileW("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                ref saInherit, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, IntPtr.Zero);
            if (hStdinNull == INVALID_HANDLE_VALUE || hStdinNull == IntPtr.Zero)
                throw new Win32Exception(Marshal.GetLastWin32Error(), "CreateFileW(NUL) failed");

            IntPtr attrSize = IntPtr.Zero;
            InitializeProcThreadAttributeList(IntPtr.Zero, 1, 0, ref attrSize);
            if (attrSize == IntPtr.Zero)
                throw new Win32Exception(Marshal.GetLastWin32Error(), "InitializeProcThreadAttributeList(size) failed");

            attrList = Marshal.AllocHGlobal(attrSize);
            if (!InitializeProcThreadAttributeList(attrList, 1, 0, ref attrSize))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "InitializeProcThreadAttributeList failed");
            attrListInitialized = true;

            handleListMem = Marshal.AllocHGlobal(IntPtr.Size * 3);
            Marshal.WriteIntPtr(handleListMem, 0, hStdinNull);
            Marshal.WriteIntPtr(handleListMem, IntPtr.Size, hStdoutWrite);
            Marshal.WriteIntPtr(handleListMem, IntPtr.Size * 2, hStderrWrite);

            if (!UpdateProcThreadAttribute(
                attrList, 0, (IntPtr)PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                handleListMem, (IntPtr)(IntPtr.Size * 3), IntPtr.Zero, IntPtr.Zero))
            {
                throw new Win32Exception(Marshal.GetLastWin32Error(), "UpdateProcThreadAttribute(HANDLE_LIST) failed");
            }

            envBlockMem = BuildUnicodeEnvironmentBlock(psi);
            var cmdLine = new StringBuilder(BuildWindowsCommandLine(psi.FileName, psi.ArgumentList));

            var siEx = new STARTUPINFOEX
            {
                StartupInfo = new STARTUPINFO
                {
                    cb = Marshal.SizeOf<STARTUPINFOEX>(),
                    dwFlags = STARTF_USESTDHANDLES,
                    hStdInput = hStdinNull,
                    hStdOutput = hStdoutWrite,
                    hStdError = hStderrWrite,
                },
                lpAttributeList = attrList,
            };

            uint flags = CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED;
            lock (_lock)
            {
                if (_stopped) return "";
                if (!CreateProcessW(
                    null, cmdLine, IntPtr.Zero, IntPtr.Zero,
                    bInheritHandles: true, flags, envBlockMem,
                    string.IsNullOrEmpty(psi.WorkingDirectory) ? null : psi.WorkingDirectory,
                    ref siEx, out PROCESS_INFORMATION pi))
                {
                    throw new Win32Exception(Marshal.GetLastWin32Error(), "CreateProcessW failed");
                }
                hProcess = pi.hProcess;
                hThread = pi.hThread;
                pid = pi.dwProcessId;
                _childHandle = hProcess;
                _childPid = pid;
                BindHandleToJobObjectLocked(hProcess);
            }

            // Close child-side pipe handles in the parent immediately so EOF arrives cleanly when child exits.
            CloseHandle(hStdoutWrite); hStdoutWrite = IntPtr.Zero;
            CloseHandle(hStderrWrite); hStderrWrite = IntPtr.Zero;
            CloseHandle(hStdinNull); hStdinNull = INVALID_HANDLE_VALUE;

            if (ResumeThread(hThread) == uint.MaxValue)
                throw new Win32Exception(Marshal.GetLastWin32Error(), "ResumeThread failed");
            CloseHandle(hThread); hThread = IntPtr.Zero;

            Log.Info($"LensServerManager: launched pid={pid} ({psi.FileName}) [handle-isolated]");

            using var outHandle = new SafeFileHandle(hStdoutRead, ownsHandle: true);
            hStdoutRead = IntPtr.Zero;
            using var errHandle = new SafeFileHandle(hStderrRead, ownsHandle: true);
            hStderrRead = IntPtr.Zero;

            var utf8NoBom = new UTF8Encoding(false);
            using var outStream = new FileStream(outHandle, FileAccess.Read, 4096, isAsync: false);
            using var errStream = new FileStream(errHandle, FileAccess.Read, 4096, isAsync: false);
            using var outReader = new StreamReader(outStream, utf8NoBom);
            using var errReader = new StreamReader(errStream, utf8NoBom);

            var outThread = new Thread(() =>
            {
                try
                {
                    string? line;
                    while ((line = outReader.ReadLine()) != null)
                        handleLine(line, false);
                }
                catch { }
            }) { IsBackground = true, Name = "SpireLens.out" };

            var errThread = new Thread(() =>
            {
                try
                {
                    string? line;
                    while ((line = errReader.ReadLine()) != null)
                        handleLine(line, true);
                }
                catch { }
            }) { IsBackground = true, Name = "SpireLens.err" };

            outThread.Start();
            errThread.Start();

            WaitForSingleObject(hProcess, INFINITE);
            outThread.Join(500);
            errThread.Join(500);

            int exitCode = 0;
            if (GetExitCodeProcess(hProcess, out uint rawCode))
                exitCode = unchecked((int)rawCode);

            string lastStage = getLastStage();
            string lastErrLine = getLastErrLine();
            WriteBootstrapLog($"=== Process exited with code {exitCode}, lastStage={lastStage} ===");

            if (!_stopped && exitCode != 0 && string.IsNullOrEmpty(lastStage))
            {
                if (!string.IsNullOrEmpty(lastErrLine))
                {
                    DetailText = $"本地服务退出（code={exitCode}）：{lastErrLine}\n日志：{BootstrapLogPath}";
                }
            }
            return lastStage;
        }
        catch (Exception ex)
        {
            WriteBootstrapLog($"[exception] {ex}");
            Log.Error($"LensServerManager start failed: {ex.Message}");
            StatusText = "启动脚本执行失败";
            DetailText = $"启动脚本执行异常：{ex.Message}\n日志：{BootstrapLogPath}";
            return "INSTALL_FAILED";
        }
        finally
        {
            if (attrListInitialized) DeleteProcThreadAttributeList(attrList);
            if (attrList != IntPtr.Zero) Marshal.FreeHGlobal(attrList);
            if (handleListMem != IntPtr.Zero) Marshal.FreeHGlobal(handleListMem);
            if (envBlockMem != IntPtr.Zero) Marshal.FreeHGlobal(envBlockMem);
            if (hThread != IntPtr.Zero) CloseHandle(hThread);
            if (hStdoutRead != IntPtr.Zero) CloseHandle(hStdoutRead);
            if (hStdoutWrite != IntPtr.Zero) CloseHandle(hStdoutWrite);
            if (hStderrRead != IntPtr.Zero) CloseHandle(hStderrRead);
            if (hStderrWrite != IntPtr.Zero) CloseHandle(hStderrWrite);
            if (hStdinNull != INVALID_HANDLE_VALUE && hStdinNull != IntPtr.Zero) CloseHandle(hStdinNull);

            lock (_lock)
            {
                if (_childHandle == hProcess)
                {
                    _childHandle = IntPtr.Zero;
                    _childPid = 0;
                }
                if (hProcess != IntPtr.Zero)
                {
                    CloseHandle(hProcess);
                    hProcess = IntPtr.Zero;
                }
            }
            CloseBootstrapLog();
        }
    }

    private static string BuildWindowsCommandLine(string exePath, IList<string> args)
    {
        var sb = new StringBuilder();
        sb.Append(QuoteWindowsArg(exePath));
        for (int i = 0; i < args.Count; i++)
        {
            sb.Append(' ');
            sb.Append(QuoteWindowsArg(args[i]));
        }
        return sb.ToString();
    }

    private static string QuoteWindowsArg(string arg)
    {
        if (string.IsNullOrEmpty(arg)) return "\"\"";
        bool needsQuotes = false;
        for (int i = 0; i < arg.Length; i++)
        {
            char c = arg[i];
            if (c == ' ' || c == '\t' || c == '"' || c == '\n' || c == '\r')
            {
                needsQuotes = true;
                break;
            }
        }
        if (!needsQuotes) return arg;

        var sb = new StringBuilder(arg.Length + 4);
        sb.Append('"');
        int backslashes = 0;
        for (int i = 0; i < arg.Length; i++)
        {
            char c = arg[i];
            if (c == '\\')
            {
                backslashes++;
            }
            else if (c == '"')
            {
                sb.Append('\\', backslashes * 2 + 1);
                sb.Append('"');
                backslashes = 0;
            }
            else
            {
                if (backslashes > 0)
                {
                    sb.Append('\\', backslashes);
                    backslashes = 0;
                }
                sb.Append(c);
            }
        }
        if (backslashes > 0) sb.Append('\\', backslashes * 2);
        sb.Append('"');
        return sb.ToString();
    }

    private static IntPtr BuildUnicodeEnvironmentBlock(ProcessStartInfo psi)
    {
        var entries = new List<KeyValuePair<string, string?>>(psi.Environment);
        entries.Sort((a, b) => StringComparer.OrdinalIgnoreCase.Compare(a.Key, b.Key));
        var sb = new StringBuilder();
        foreach (var kv in entries)
        {
            if (string.IsNullOrEmpty(kv.Key) || kv.Value == null) continue;
            sb.Append(kv.Key).Append('=').Append(kv.Value).Append('\0');
        }
        sb.Append('\0');
        byte[] bytes = Encoding.Unicode.GetBytes(sb.ToString());
        IntPtr mem = Marshal.AllocHGlobal(bytes.Length);
        Marshal.Copy(bytes, 0, mem, bytes.Length);
        return mem;
    }

    private ProcessStartInfo? BuildStartInfo(string serverDir, string vocabDir, string radarCkpt, int gamePid)
    {
        string device = string.IsNullOrWhiteSpace(_cfg.Device) ? "cpu" : _cfg.Device.Trim();
        int threads = Math.Max(1, _cfg.CpuThreads);
        string policyWeights = ResolvePolicyWeights();
        if (!string.IsNullOrEmpty(policyWeights))
        {
            Log.Info($"LensServerManager: mounting Slot-1 policy weights from {policyWeights}");
        }
        else
        {
            Log.Info("LensServerManager: Slot-1 unmounted (Pure-Coach Mode)");
        }
        ProcessStartInfo psi;

        if (OperatingSystem.IsWindows())
        {
            string scriptPath = Path.Combine(serverDir, "start_server.ps1");
            if (!File.Exists(scriptPath))
            {
                StatusText = "缺少 start_server.ps1";
                DetailText = $"未找到启动脚本：{scriptPath}";
                return null;
            }
            string psExe = Path.Combine(System.Environment.SystemDirectory, @"WindowsPowerShell\v1.0\powershell.exe");
            if (!File.Exists(psExe)) psExe = "powershell.exe";
            psi = new ProcessStartInfo
            {
                FileName = psExe,
                WorkingDirectory = serverDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
            };
            psi.ArgumentList.Add("-NoProfile");
            psi.ArgumentList.Add("-ExecutionPolicy");
            psi.ArgumentList.Add("Bypass");
            psi.ArgumentList.Add("-File");
            psi.ArgumentList.Add(scriptPath);
            psi.ArgumentList.Add("-HostAddr");
            psi.ArgumentList.Add(_cfg.ServerHost);
            psi.ArgumentList.Add("-Port");
            psi.ArgumentList.Add(_cfg.ServerPort.ToString());
            psi.ArgumentList.Add("-VocabDir");
            psi.ArgumentList.Add(vocabDir);
            psi.ArgumentList.Add("-RadarWeights");
            psi.ArgumentList.Add(radarCkpt);
            psi.ArgumentList.Add("-Device");
            psi.ArgumentList.Add(device);
            psi.ArgumentList.Add("-Threads");
            psi.ArgumentList.Add(threads.ToString());
            psi.ArgumentList.Add("-ParentPid");
            psi.ArgumentList.Add(gamePid.ToString());
            psi.ArgumentList.Add("-DataDir");
            psi.ArgumentList.Add(_dataDir);
            if (!_cfg.AllowAutoBootstrap)
            {
                psi.ArgumentList.Add("-NoAutoInstall");
            }
            if (!string.IsNullOrWhiteSpace(policyWeights))
            {
                psi.ArgumentList.Add("-PolicyWeights");
                psi.ArgumentList.Add(policyWeights);
            }
            if (!string.IsNullOrWhiteSpace(_cfg.PythonPath))
            {
                psi.ArgumentList.Add("-PythonExe");
                psi.ArgumentList.Add(_cfg.PythonPath.Trim());
            }
        }
        else
        {
            string scriptPath = Path.Combine(serverDir, "start_server.sh");
            if (!File.Exists(scriptPath))
            {
                StatusText = "缺少 start_server.sh";
                DetailText = $"未找到启动脚本：{scriptPath}";
                return null;
            }
            psi = new ProcessStartInfo
            {
                FileName = "/bin/sh",
                WorkingDirectory = serverDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
            };
            psi.ArgumentList.Add(scriptPath);
            psi.ArgumentList.Add("--host");
            psi.ArgumentList.Add(_cfg.ServerHost);
            psi.ArgumentList.Add("--port");
            psi.ArgumentList.Add(_cfg.ServerPort.ToString());
            psi.ArgumentList.Add("--vocab-dir");
            psi.ArgumentList.Add(vocabDir);
            psi.ArgumentList.Add("--radar-weights");
            psi.ArgumentList.Add(radarCkpt);
            psi.ArgumentList.Add("--device");
            psi.ArgumentList.Add(device);
            psi.ArgumentList.Add("--threads");
            psi.ArgumentList.Add(threads.ToString());
            psi.ArgumentList.Add("--parent-pid");
            psi.ArgumentList.Add(gamePid.ToString());
            psi.ArgumentList.Add("--data-dir");
            psi.ArgumentList.Add(_dataDir);
            if (!_cfg.AllowAutoBootstrap)
            {
                psi.ArgumentList.Add("--no-auto-install");
            }
            if (!string.IsNullOrWhiteSpace(policyWeights))
            {
                psi.ArgumentList.Add("--policy-weights");
                psi.ArgumentList.Add(policyWeights);
            }
            if (!string.IsNullOrWhiteSpace(_cfg.PythonPath))
            {
                psi.ArgumentList.Add("--python");
                psi.ArgumentList.Add(_cfg.PythonPath.Trim());
            }
        }

        psi.Environment["PYTHONUTF8"] = "1";
        psi.Environment["PYTHONUNBUFFERED"] = "1";
        return psi;
    }

    private static string T(string zh, string en) => Decisions.Labels.Chinese ? zh : en;

    private void ApplyStage(string stage)
    {
        switch (stage)
        {
            case "INSTALLING_PYTHON":
                IsBootstrapping = true;
                StatusText = T("首次配置：下载独立 Python...", "Setup: Downloading Portable Python...");
                DetailText = T(
                    $"本机未检测到现成可用 Python+PyTorch，正在下载约 11 MB 绿色便携版 Python 3.11.9（严格隔离存放于 {_dataDir}\\runtime，绝不改系统环境）...",
                    $"Downloading isolated portable Python 3.11.9 (~11 MB) into {_dataDir}\\runtime (system untouched)..."
                );
                break;
            case "CREATING_VENV":
                IsBootstrapping = true;
                StatusText = T("首次配置：创建独立环境...", "Setup: Creating Isolated Venv...");
                DetailText = T(
                    $"正在创建隔离虚拟环境（{_dataDir}\\runtime\\venv），完成后自动安装 CPU 版 PyTorch 与 NumPy...",
                    $"Creating isolated venv ({_dataDir}\\runtime\\venv), then installing CPU PyTorch & NumPy..."
                );
                break;
            case "INSTALLING_DEPS":
                IsBootstrapping = true;
                StatusText = T("首次配置：安装 CPU 版 PyTorch...", "Setup: Installing CPU PyTorch...");
                DetailText = T(
                    "正在测速国内/官方 PyTorch CPU 源并零缓存安装依赖（首次约 1~3 分钟，不留全局 pip 缓存，完成后无需重启游戏）...",
                    "Installing CPU-only PyTorch & NumPy with --no-cache-dir (1-3 min first time; no restart needed)..."
                );
                break;
            case "STARTING_SERVER":
                IsBootstrapping = true;
                StatusText = T("正在加载 RadarNet v2.2...", "Loading RadarNet v2.2...");
                DetailText = T(
                    "Python 运行时已通过严格自检，正在加载内置 RadarNet v2.2 全六职业独立权重并开启本地 TCP 服务...",
                    "Python runtime verified. Loading independent RadarNet v2.2 weights..."
                );
                break;
            case "READY":
                IsBootstrapping = false;
                HasFailed = false;
                StatusText = T("服务已就绪，连接中...", "Server ready, connecting...");
                DetailText = "";
                break;
            case "AUTO_DISABLED":
                IsBootstrapping = false;
                HasFailed = true;
                StatusText = T("未找到现成 Python（已禁自动下载）", "No Ready Python (Auto-Install Off)");
                DetailText = T(
                    $"配置已关闭自动下载（AllowAutoBootstrap=false），且未检测到含 torch>=2.2 与 numpy 的现成 64 位 Python。\n请重新运行安装包或手动在 SpireLens.config.json 填写 PythonPath。\n日志：{BootstrapLogPath}",
                    $"AllowAutoBootstrap is false and no 64-bit Python with torch>=2.2 & numpy was found.\nRe-run the installer or set PythonPath in SpireLens.config.json.\nLog: {BootstrapLogPath}"
                );
                break;
            case "BAD_EXPLICIT_PYTHON":
                IsBootstrapping = false;
                HasFailed = true;
                StatusText = T("指定 Python 未通过严格检查", "Configured Python Failed Check");
                DetailText = T(
                    $"配置中指定的 PythonPath 不存在或未通过 64 位/torch>=2.2/numpy 自检。\n请修正 SpireLens.config.json 中的 PythonPath 或留空。\n日志：{BootstrapLogPath}",
                    $"Configured PythonPath is missing or failed 64-bit / torch>=2.2 / numpy self-test.\nFix or clear PythonPath in SpireLens.config.json.\nLog: {BootstrapLogPath}"
                );
                break;
            case "UNSUPPORTED_PLATFORM":
                IsBootstrapping = false;
                HasFailed = true;
                StatusText = T("不支持的系统架构", "Unsupported Platform");
                DetailText = T(
                    $"SpireLens 自动安装仅支持 64 位 x64 (AMD64) Windows；已终止以免写入无效文件。\n日志：{BootstrapLogPath}",
                    $"Auto-bootstrap requires 64-bit x64 (AMD64) Windows; aborted cleanly.\nLog: {BootstrapLogPath}"
                );
                break;
            case "MISSING_VCREDIST":
                IsBootstrapping = false;
                HasFailed = true;
                StatusText = T("缺少 VC++ 运行库", "Missing VC++ Runtime");
                DetailText = T(
                    $"检测到系统缺少 Microsoft Visual C++ 2015-2022 x64 运行库（vcruntime140.dll），PyTorch 无法运行；已提前终止下载避免浪费磁盘。\n安装微软官方 VC++ x64 运行库后重启游戏即可。\n日志：{BootstrapLogPath}",
                    $"Missing Microsoft Visual C++ 2015-2022 x64 runtime (vcruntime140.dll). Aborted before downloading PyTorch.\nInstall VC++ Redistributable x64 and restart.\nLog: {BootstrapLogPath}"
                );
                break;
            case "LOW_DISK_SPACE":
                IsBootstrapping = false;
                HasFailed = true;
                StatusText = T("磁盘可用空间不足", "Insufficient Disk Space");
                DetailText = T(
                    $"目标盘剩余空间低于 1.5 GB，已提前终止自动下载以免塞满磁盘。\n清理空间或通过环境变量 SPIRELENS_HOME 指定其他盘目录后重试。\n日志：{BootstrapLogPath}",
                    $"Less than 1.5 GB free on target drive; aborted before downloading.\nFree disk space or set SPIRELENS_HOME to another drive.\nLog: {BootstrapLogPath}"
                );
                break;
            case "NO_PYTHON":
                IsBootstrapping = false;
                HasFailed = true;
                StatusText = T("未找到可用 Python", "No Usable Python Found");
                DetailText = T(
                    $"未能获取通过严格校验的 Python 3.10-3.13（已自动清理临时文件）。\n请检查网络后重试，或查看日志：\n{BootstrapLogPath}",
                    $"Failed to obtain a verified Python 3.10-3.13 (temp files cleaned).\nCheck network or see log:\n{BootstrapLogPath}"
                );
                break;
            case "NO_MODELS":
                IsBootstrapping = false;
                HasFailed = true;
                StatusText = T("缺少 RadarNet 权重", "Missing RadarNet Weights");
                DetailText = T(
                    $"未找到内置 RadarNet_v21_IRONCLAD.pt（或其他 RadarNet 权重），请重新校验 Mod 文件。\n日志：{BootstrapLogPath}",
                    $"Bundled RadarNet_v21_IRONCLAD.pt (or fallback RadarNet weight) not found. Verify mod files.\nLog: {BootstrapLogPath}"
                );
                break;
            case "INSTALL_FAILED":
                IsBootstrapping = false;
                HasFailed = true;
                StatusText = T("依赖自动安装失败（已清理残留）", "Setup Failed (Cleaned Up)");
                DetailText = T(
                    $"首次环境配置未完成（常见原因：网络断开或代理拦截），暂存目录已自动清理无残留。\n恢复网络后重启游戏或重新运行安装包即可。\n详细日志：{BootstrapLogPath}",
                    $"Environment setup failed (often network/proxy). All staging files were rolled back cleanly.\nLog: {BootstrapLogPath}"
                );
                break;
        }
    }

    private void ApplyProgress(string msg)
    {
        if (string.IsNullOrWhiteSpace(msg)) return;
        string compact = msg.Length > 34 ? msg.Substring(0, 34) + "…" : msg;
        StatusText = compact;
        DetailText = $"首次环境自动初始化中（完成后下次启动无需等待，且无需重启游戏）：\n{msg}\n\n日志文件：{BootstrapLogPath}";
    }

    private string ResolveRadarWeights()
    {
        if (!string.IsNullOrWhiteSpace(_cfg.RadarWeights))
        {
            string explicitPath = _cfg.RadarWeights.Trim();
            if (File.Exists(explicitPath)) return explicitPath;
        }
        string modelsDir = Path.Combine(_modDir, "models");
        string v21Ic = Path.Combine(modelsDir, "RadarNet_v21_IRONCLAD.pt");
        if (File.Exists(v21Ic)) return v21Ic;
        if (Directory.Exists(modelsDir))
        {
            string[] v21Any = Directory.GetFiles(modelsDir, "RadarNet_v21_*.pt");
            if (v21Any.Length > 0)
            {
                Array.Sort(v21Any, StringComparer.OrdinalIgnoreCase);
                return v21Any[0];
            }
        }
        string v20Ic = Path.Combine(modelsDir, "RadarNet_v20_IRONCLAD.pt");
        if (File.Exists(v20Ic)) return v20Ic;
        if (Directory.Exists(modelsDir))
        {
            string[] v20Any = Directory.GetFiles(modelsDir, "RadarNet_v20_*.pt");
            if (v20Any.Length > 0)
            {
                Array.Sort(v20Any, StringComparer.OrdinalIgnoreCase);
                return v20Any[0];
            }
        }
        string v12 = Path.Combine(modelsDir, "RadarNet_v12_best.pt");
        if (File.Exists(v12)) return v12;
        string v11 = Path.Combine(modelsDir, "RadarNet_v11_best.pt");
        if (File.Exists(v11)) return v11;
        return v21Ic;
    }

    /// <summary>
    /// Resolves Slot-1 policy weights (single .pt file or per-character models directory).
    /// Strictly read-only: checks explicit PolicyWeights first, then auto-discovers SpireAdvisor's
    /// local models_dir when AutoDiscoverAdvisorPolicy is enabled. Never writes to SpireAdvisor files.
    /// </summary>
    private string ResolvePolicyWeights()
    {
        if (!string.IsNullOrWhiteSpace(_cfg.PolicyWeights))
        {
            string explicitPath = _cfg.PolicyWeights.Trim();
            if (File.Exists(explicitPath) || Directory.Exists(explicitPath))
            {
                return explicitPath;
            }
            Log.Warn($"LensServerManager: configured PolicyWeights not found: {explicitPath}");
        }

        if (!_cfg.AutoDiscoverAdvisorPolicy)
        {
            return "";
        }

        List<string> candidateDirs = new List<string>(8);
        List<string> cfgFiles = new List<string>(4);

        try
        {
            string? parentDir = Directory.GetParent(_modDir)?.FullName;
            if (!string.IsNullOrEmpty(parentDir))
            {
                // Sibling in <GameDir>/mods/SpireAdvisor or Steam workshop sibling 3845124339
                cfgFiles.Add(Path.Combine(parentDir, "SpireAdvisor", "SpireAdvisor.config.json"));
                cfgFiles.Add(Path.Combine(parentDir, "3845124339", "SpireAdvisor.config.json"));
            }
            string localApp = System.Environment.GetFolderPath(System.Environment.SpecialFolder.LocalApplicationData);
            if (!string.IsNullOrEmpty(localApp))
            {
                cfgFiles.Add(Path.Combine(localApp, "SpireAdvisor", "SpireAdvisor.config.json"));
            }

            foreach (string cf in cfgFiles)
            {
                string? mdir = TryReadAdvisorModelsDir(cf);
                if (!string.IsNullOrEmpty(mdir))
                {
                    candidateDirs.Add(mdir);
                }
            }

            if (!string.IsNullOrEmpty(localApp))
            {
                candidateDirs.Add(Path.Combine(localApp, "SpireAdvisor", "models"));
            }
            if (!string.IsNullOrEmpty(parentDir))
            {
                candidateDirs.Add(Path.Combine(parentDir, "SpireAdvisor", "models"));
                candidateDirs.Add(Path.Combine(parentDir, "3845124339", "models"));
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"LensServerManager: Advisor policy discovery warning: {ex.Message}");
        }

        HashSet<string> seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string dir in candidateDirs)
        {
            if (string.IsNullOrWhiteSpace(dir)) continue;
            string norm;
            try { norm = Path.GetFullPath(dir); }
            catch { continue; }
            if (!seen.Add(norm) || !Directory.Exists(norm)) continue;
            if (DirectoryHasSpireNetWeights(norm))
            {
                return norm;
            }
        }
        return "";
    }

    private static string? TryReadAdvisorModelsDir(string configFile)
    {
        try
        {
            if (!File.Exists(configFile)) return null;
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(configFile, Encoding.UTF8));
            if (doc.RootElement.TryGetProperty("models_dir", out JsonElement el) && el.ValueKind == JsonValueKind.String)
            {
                string raw = (el.GetString() ?? "").Trim();
                if (string.IsNullOrEmpty(raw)) return null;
                if (Path.IsPathRooted(raw)) return raw;
                string? baseDir = Path.GetDirectoryName(configFile);
                return string.IsNullOrEmpty(baseDir) ? raw : Path.Combine(baseDir, raw);
            }
        }
        catch { }
        return null;
    }

    private static bool DirectoryHasSpireNetWeights(string dir)
    {
        try
        {
            foreach (string f in Directory.GetFiles(dir, "*.pt"))
            {
                string name = Path.GetFileName(f);
                if (name.StartsWith("RadarNet", StringComparison.OrdinalIgnoreCase)
                    || name.StartsWith("ArrivalHPHead", StringComparison.OrdinalIgnoreCase)
                    || name.Contains("adapter", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }
                return true;
            }
        }
        catch { }
        return false;
    }

    private void OpenBootstrapLog()
    {
        try
        {
            Directory.CreateDirectory(_dataDir);
            _bootLog = new StreamWriter(BootstrapLogPath, append: false, new UTF8Encoding(false)) { AutoFlush = true };
        }
        catch
        {
            _bootLog = null;
        }
    }

    private void WriteBootstrapLog(string line)
    {
        try { _bootLog?.WriteLine(line); } catch { }
    }

    private void CloseBootstrapLog()
    {
        try { _bootLog?.Dispose(); } catch { }
        _bootLog = null;
    }

    private static bool IsLoopbackHost(string? host)
    {
        if (string.IsNullOrWhiteSpace(host)) return false;
        string h = host.Trim().ToLowerInvariant();
        return h == "127.0.0.1" || h == "localhost" || h == "::1";
    }

    private static bool IsPortListening(string host, int port)
    {
        try
        {
            using TcpClient tcp = new TcpClient();
            IAsyncResult ar = tcp.BeginConnect(host.Trim(), port, null, null);
            bool ok = ar.AsyncWaitHandle.WaitOne(250);
            if (ok) tcp.EndConnect(ar);
            return ok;
        }
        catch
        {
            return false;
        }
    }

    private void BindToJobObjectLocked(Process p)
    {
        if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows)) return;
        try { BindHandleToJobObjectLocked(p.Handle); } catch { }
    }

    private void BindHandleToJobObjectLocked(IntPtr hProcess)
    {
        if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows) || hProcess == IntPtr.Zero) return;
        try
        {
            if (!_jobInitAttempted)
            {
                _jobInitAttempted = true;
                _jobHandle = CreateJobObjectW(IntPtr.Zero, null);
                if (_jobHandle != IntPtr.Zero)
                {
                    var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
                    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                    SetInformationJobObject(_jobHandle, JobObjectExtendedLimitInformation, ref info, (uint)Marshal.SizeOf<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>());
                }
            }
            if (_jobHandle != IntPtr.Zero)
            {
                AssignProcessToJobObject(_jobHandle, hProcess);
            }
        }
        catch { }
    }

    public void Stop()
    {
        if (_stopped) return;
        _stopped = true;
        try { _wake.Set(); } catch { }
        lock (_lock)
        {
            try
            {
                if (_proc != null && !_proc.HasExited)
                {
                    _proc.Kill(entireProcessTree: true);
                }
            }
            catch { }
            if (_childPid > 0)
            {
                try
                {
                    using Process p = Process.GetProcessById(_childPid);
                    if (!p.HasExited) p.Kill(entireProcessTree: true);
                }
                catch { }
            }
            if (_childHandle != IntPtr.Zero)
            {
                try { TerminateProcess(_childHandle, 1); } catch { }
            }
            if (_jobHandle != IntPtr.Zero)
            {
                try { CloseHandle(_jobHandle); } catch { }
                _jobHandle = IntPtr.Zero;
            }
            CloseBootstrapLog();
        }
    }

    public void Dispose() => Stop();
}
