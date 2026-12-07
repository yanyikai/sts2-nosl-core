using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;

// Exercise the installed Harmony prefix on a deferred input without starting a game or using seeds.
if (args.Length != 4 || !int.TryParse(args[3], out int expectedPasses))
    throw new ArgumentException("Supply DRIVER_DLL HOST_DEPENDENCY_DIR GAME_DIR EXPECTED_PASSES.");
var directories = new[] { Path.GetFullPath(args[1]), Path.GetFullPath(args[2]) };
AssemblyLoadContext.Default.Resolving += (context, name) =>
{
    foreach (string directory in directories)
    {
        string file = Path.Combine(directory, name.Name + ".dll");
        if (File.Exists(file)) return context.LoadFromAssemblyPath(file);
    }
    return null;
};
Assembly assembly = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.GetFullPath(args[0]));
Type hostType = assembly.GetType("SpireHost.Driver.HostSession", throwOnError:true)!;
Type prefixType = assembly.GetType("SpireHost.Driver.DrawPileKnowledgePatches", throwOnError:true)!;
const BindingFlags privateInstance = BindingFlags.Instance | BindingFlags.NonPublic;
FieldInfo driverField = hostType.GetField("_driver", privateInstance)!;
FieldInfo contextField = driverField.FieldType.GetField("_ctx", privateInstance)!;
object host = RuntimeHelpers.GetUninitializedObject(hostType);
object driver = RuntimeHelpers.GetUninitializedObject(driverField.FieldType);
// CurrentCtx() requires the presence of a measurement session. The iterator yields zero-data
// structs (Original=null). The prefix short-circuits every card before reading context fields.
contextField.SetValue(driver, RuntimeHelpers.GetUninitializedObject(contextField.FieldType));
driverField.SetValue(host, driver);
hostType.GetProperty("Current")!.GetSetMethod(nonPublic:true)!.Invoke(null,[host]);
MethodInfo prefix = prefixType.GetMethod("TransformPrefix", BindingFlags.NonPublic | BindingFlags.Static)!;
Type sequence = prefix.GetParameters()[0].ParameterType;
if (sequence.IsByRef) sequence = sequence.GetElementType()!;
Type transformation = sequence.GetGenericArguments()[0];
int evaluations = 0;
const int count = 8;
object options = typeof(Deferred).GetMethod(nameof(Deferred.Make))!
    .MakeGenericMethod(transformation).Invoke(null,[count, (Action)(() => evaluations++)])!;
object?[] arguments = [options, null];
prefix.Invoke(null,arguments);
int observerEvaluations = evaluations;
// CardCmd.Transform calls transformations.ToArray(). Count that materialization on the
// actual argument passed onward by the prefix (which Harmony allows it to replace by ref).
var captured = ((IEnumerable)arguments[0]!).Cast<object>().ToArray();
if (captured.Length != count || observerEvaluations != count || evaluations != expectedPasses * count)
    throw new InvalidOperationException($"Unexpected evaluations: observer={observerEvaluations}, total={evaluations}.");
if (expectedPasses == 1)
{
    foreach (string extraName in new[] { "CmdAddPrefix", "UpgradePrefix" })
    {
        MethodInfo extra = prefixType.GetMethod(extraName, BindingFlags.NonPublic | BindingFlags.Static)!;
        if (!extra.GetParameters()[0].ParameterType.IsByRef)
            throw new InvalidOperationException($"{extraName} must accept ref IEnumerable<CardModel> to avoid double enumeration.");
    }
}
Console.WriteLine($"observer={observerEvaluations} total={evaluations} entries={count}");

static class Deferred
{
    public static IEnumerable<T> Make<T>(int count, Action evaluate) where T : struct
    {
        for (int i=0; i<count; i++) { evaluate(); yield return default; }
    }
}
