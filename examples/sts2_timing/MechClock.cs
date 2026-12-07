using System.Diagnostics;
using System.Runtime.InteropServices;

internal static class MechClock
{
    [StructLayout(LayoutKind.Sequential)]
    private struct Timespec { internal long Seconds, Nanoseconds; }
    [DllImport("libc", EntryPoint = "clock_gettime")]
    private static extern int ClockGetTime(int id, out Timespec value);
    private static long Cpu(int clock)
    {
        if (ClockGetTime(clock, out var stamp) != 0) throw new InvalidOperationException("Linux CPU clock failed");
        return stamp.Seconds * 1_000_000_000L + stamp.Nanoseconds;
    }
    private static long ticks, since, threadStart, processStart, threadNs, processNs, crossNs;
    private static int startingThread, crosses;
    private static bool advancing;
    private static int depth, direct;

    internal static void Advance()
    {
        if (advancing) return;
        startingThread = Environment.CurrentManagedThreadId;
        processStart = Cpu(2);
        threadStart = Cpu(3);
        since = Stopwatch.GetTimestamp();
        advancing = true;
    }

    internal static void InSource()
    {
        if (!advancing) return;
        ticks += Stopwatch.GetTimestamp() - since;
        long process = Cpu(2) - processStart;
        processNs += process;
        if (startingThread == Environment.CurrentManagedThreadId) threadNs += Cpu(3) - threadStart;
        else { crosses++; crossNs += process; }
        advancing = false;
    }

    internal static void EnterSource() { InSource(); depth++; }
    internal static void LeaveSource() { if (--depth == 0) Advance(); }
    internal static void Answered()
    {
        if (depth == 0) { direct++; Advance(); }
    }
    internal static object Snapshot()
    {
        InSource();
        return new { advanceNs = (long)(ticks * (1_000_000_000.0 / Stopwatch.Frequency)), direct,
                     threadNs, processNs, crosses, crossNs };
    }
}
