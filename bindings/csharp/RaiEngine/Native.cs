using System.Reflection;
using System.Runtime.InteropServices;

namespace Rai;

/// <summary>Raw P/Invoke surface of rai.h. Prefer <see cref="RaiEngine"/>.</summary>
internal static unsafe partial class Native
{
    internal const string Lib = "rai_engine";

    private static string? _explicitPath;
    private static int _resolverSet;

    /// <summary>Use a specific native library file (call before any other API).</summary>
    internal static void SetLibraryPath(string path) => _explicitPath = path;

    internal static void EnsureResolver()
    {
        if (Interlocked.Exchange(ref _resolverSet, 1) == 1) return;
        NativeLibrary.SetDllImportResolver(typeof(Native).Assembly, Resolve);
    }

    private static IntPtr Resolve(string name, Assembly asm, DllImportSearchPath? path)
    {
        if (name != Lib) return IntPtr.Zero;
        var explicitPath = _explicitPath ?? Environment.GetEnvironmentVariable("RAI_ENGINE_LIB");
        if (!string.IsNullOrEmpty(explicitPath) && NativeLibrary.TryLoad(explicitPath, out var h)) return h;
        return NativeLibrary.TryLoad(name, asm, path, out h) ? h : IntPtr.Zero;
    }

    [LibraryImport(Lib)] internal static partial IntPtr rai_version();
    [LibraryImport(Lib)] internal static partial void rai_string_free(IntPtr s);
    [LibraryImport(Lib)] internal static partial IntPtr rai_devices();
    [LibraryImport(Lib)] internal static partial IntPtr rai_engine_new(byte* config, IntPtr* err);
    [LibraryImport(Lib)] internal static partial void rai_engine_free(IntPtr e);
    [LibraryImport(Lib)] internal static partial IntPtr rai_engine_load_model(IntPtr e, byte* name, byte* path, byte* options, IntPtr* err);
    [LibraryImport(Lib)] internal static partial int rai_engine_unload_model(IntPtr e, byte* name, IntPtr* err);
    [LibraryImport(Lib)] internal static partial int rai_engine_rename_model(IntPtr e, byte* from, byte* to, IntPtr* err);
    [LibraryImport(Lib)] internal static partial IntPtr rai_engine_info(IntPtr e, IntPtr* err);
    [LibraryImport(Lib)]
    internal static partial IntPtr rai_engine_run(IntPtr e, byte* task, byte* request,
        delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int> cb, IntPtr user, IntPtr* err);
    [LibraryImport(Lib)]
    internal static partial int rai_engine_register_pipeline(IntPtr e, byte* name,
        delegate* unmanaged[Cdecl]<IntPtr, IntPtr, IntPtr, int> cb, IntPtr user, IntPtr* err);
    [LibraryImport(Lib)] internal static partial int rai_engine_unregister_pipeline(IntPtr e, byte* name, IntPtr* err);
    [LibraryImport(Lib)] internal static partial IntPtr rai_pipeline_call(IntPtr ctx, byte* op, byte* args, IntPtr* err);
    [LibraryImport(Lib)] internal static partial int rai_pipeline_set_result(IntPtr ctx, byte* result, IntPtr* err);
    [LibraryImport(Lib)] internal static partial int rai_pipeline_set_error(IntPtr ctx, byte* message);
    [LibraryImport(Lib)] internal static partial int rai_pipeline_emit(IntPtr ctx, byte* ev);
    [LibraryImport(Lib)] internal static partial IntPtr rai_model_convert(byte* src, byte* dst, byte* options, IntPtr* err);
    [LibraryImport(Lib)] internal static partial IntPtr rai_model_inspect(byte* path, IntPtr* err);
    [LibraryImport(Lib)] internal static partial IntPtr rai_model_init(byte* path, byte* options, IntPtr* err);
    [LibraryImport(Lib)] internal static partial IntPtr rai_model_preset(byte* name, IntPtr* err);
    [LibraryImport(Lib)] internal static partial IntPtr rai_preprocess(byte* request, IntPtr* err);

    /// <summary>Takes ownership of a library string.</summary>
    internal static string? Take(IntPtr p)
    {
        if (p == IntPtr.Zero) return null;
        try { return Marshal.PtrToStringUTF8(p); }
        finally { rai_string_free(p); }
    }
}

/// <summary>UTF-8, NUL-terminated copy of a managed string (null stays null).</summary>
internal readonly unsafe struct Utf8 : IDisposable
{
    private readonly IntPtr _p;
    public Utf8(string? s) => _p = s is null ? IntPtr.Zero : Marshal.StringToCoTaskMemUTF8(s);
    public byte* Ptr => (byte*)_p;
    public void Dispose() { if (_p != IntPtr.Zero) Marshal.FreeCoTaskMem(_p); }
}
