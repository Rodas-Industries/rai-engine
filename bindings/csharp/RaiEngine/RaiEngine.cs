using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;

namespace Rai;

/// <summary>Error raised by the native engine. <see cref="Code"/> is stable (e.g. "invalid_request", "not_found").</summary>
public sealed class RaiException(string code, string message) : Exception($"[{code}] {message}")
{
    public string Code { get; } = code;
    public string RawMessage { get; } = message;
}

/// <summary>A rai-engine instance. Thread-safe: share one per process.</summary>
public sealed unsafe class RaiEngine : IDisposable
{
    private IntPtr _handle;

    /// <summary>Path of the native library (default: RAI_ENGINE_LIB or the loader search path).</summary>
    public static void UseNativeLibrary(string path) => Native.SetLibraryPath(path);

    public static string Version
    {
        get { Native.EnsureResolver(); return Marshal.PtrToStringUTF8(Native.rai_version()) ?? "?"; }
    }

    public static JsonNode Devices()
    {
        Native.EnsureResolver();
        return JsonNode.Parse(Native.Take(Native.rai_devices())!)!;
    }

    public RaiEngine(string configJson = "{}")
    {
        Native.EnsureResolver();
        using var c = new Utf8(configJson);
        IntPtr err = default;
        _handle = Native.rai_engine_new(c.Ptr, &err);
        if (_handle == IntPtr.Zero) throw Error(err);
    }

    public RaiEngine(JsonNode config) : this(config.ToJsonString()) { }

    internal static RaiException Error(IntPtr err)
    {
        var json = Native.Take(err);
        if (json is null) return new RaiException("unknown", "native call failed");
        try
        {
            var n = JsonNode.Parse(json)!;
            return new RaiException((string?)n["code"] ?? "unknown", (string?)n["message"] ?? json);
        }
        catch (JsonException) { return new RaiException("unknown", json); }
    }

    private IntPtr H => _handle != IntPtr.Zero ? _handle : throw new ObjectDisposedException(nameof(RaiEngine));

    private static JsonNode Parse(IntPtr p, IntPtr err) =>
        p == IntPtr.Zero ? throw Error(err) : JsonNode.Parse(Native.Take(p)!)!;

    /// <summary>Load or hot-replace model <paramref name="name"/>.</summary>
    public JsonNode LoadModel(string name, string path, JsonNode? options = null)
    {
        using var n = new Utf8(name);
        using var p = new Utf8(path);
        using var o = new Utf8(options?.ToJsonString());
        IntPtr err = default;
        return Parse(Native.rai_engine_load_model(H, n.Ptr, p.Ptr, o.Ptr, &err), err);
    }

    public void UnloadModel(string name)
    {
        using var n = new Utf8(name);
        IntPtr err = default;
        if (Native.rai_engine_unload_model(H, n.Ptr, &err) != 0) throw Error(err);
    }

    /// <summary>Atomically rename <paramref name="from"/> to <paramref name="to"/> (replacing it).</summary>
    public void RenameModel(string from, string to)
    {
        using var f = new Utf8(from);
        using var t = new Utf8(to);
        IntPtr err = default;
        if (Native.rai_engine_rename_model(H, f.Ptr, t.Ptr, &err) != 0) throw Error(err);
    }

    public JsonNode Info()
    {
        IntPtr err = default;
        return Parse(Native.rai_engine_info(H, &err), err);
    }

    private sealed class CallbackState(Func<string, bool> onEvent, CancellationToken ct)
    {
        public readonly Func<string, bool> OnEvent = onEvent;
        public readonly CancellationToken Token = ct;
        public Exception? Error;
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static int OnNativeEvent(IntPtr user, IntPtr ev)
    {
        var state = (CallbackState)GCHandle.FromIntPtr(user).Target!;
        try
        {
            if (state.Token.IsCancellationRequested) return 1;
            return state.OnEvent(Marshal.PtrToStringUTF8(ev) ?? "{}") ? 0 : 1;
        }
        catch (Exception e)
        {
            state.Error = e;
            return 1;
        }
    }

    /// <summary>Run a task with raw JSON. Blocks the calling thread.</summary>
    public string RunRaw(string task, string requestJson, Func<string, bool>? onEvent = null, CancellationToken ct = default)
    {
        using var t = new Utf8(task);
        using var r = new Utf8(requestJson);
        IntPtr err = default;
        IntPtr res;
        if (onEvent is null && !ct.CanBeCanceled)
        {
            res = Native.rai_engine_run(H, t.Ptr, r.Ptr, null, IntPtr.Zero, &err);
        }
        else
        {
            var state = new CallbackState(onEvent ?? (_ => true), ct);
            var gch = GCHandle.Alloc(state);
            try
            {
                res = Native.rai_engine_run(H, t.Ptr, r.Ptr, &OnNativeEvent, GCHandle.ToIntPtr(gch), &err);
            }
            finally { gch.Free(); }
            if (state.Error is not null) { Native.Take(res); Native.Take(err); throw state.Error; }
        }
        if (res == IntPtr.Zero) throw Error(err);
        return Native.Take(res)!;
    }

    /// <summary>Run a task. <paramref name="onEvent"/> receives streaming events; return false to cancel.</summary>
    public JsonNode Run(string task, JsonNode? request = null, Func<JsonNode, bool>? onEvent = null, CancellationToken ct = default)
    {
        Func<string, bool>? raw = onEvent is null ? null : s => onEvent(JsonNode.Parse(s)!);
        return JsonNode.Parse(RunRaw(task, request?.ToJsonString() ?? "{}", raw, ct))!;
    }

    /// <summary>Run on the thread pool.</summary>
    public Task<JsonNode> RunAsync(string task, JsonNode? request = null, CancellationToken ct = default) =>
        Task.Run(() => Run(task, request, null, ct), ct);

    /// <summary>Stream events; the last item is <c>{"type":"result","result":{...}}</c>.</summary>
    public async IAsyncEnumerable<JsonNode> StreamAsync(string task, JsonNode? request = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        var ch = Channel.CreateUnbounded<JsonNode>(new UnboundedChannelOptions { SingleReader = true });
        var worker = Task.Run(() =>
        {
            try
            {
                var result = Run(task, request, ev => ch.Writer.TryWrite(ev), ct);
                ch.Writer.TryWrite(new JsonObject { ["type"] = "result", ["result"] = result });
                ch.Writer.TryComplete();
            }
            catch (Exception e) { ch.Writer.TryComplete(e); }
        }, CancellationToken.None);
        await foreach (var ev in ch.Reader.ReadAllAsync(ct).ConfigureAwait(false)) yield return ev;
        await worker.ConfigureAwait(false);
    }

    public void Dispose()
    {
        var h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
        if (h != IntPtr.Zero) Native.rai_engine_free(h);
        GC.SuppressFinalize(this);
    }

    ~RaiEngine() => Dispose();
}

/// <summary>Model file utilities.</summary>
public static unsafe class RaiModels
{
    /// <summary>Re-encode a model, e.g. to "q8_0" or "f16".</summary>
    public static JsonNode Convert(string src, string dst, string dtype = "q8_0", JsonNode? manifestPatch = null)
    {
        Native.EnsureResolver();
        var opts = new JsonObject { ["dtype"] = dtype };
        if (manifestPatch is not null) opts["manifest"] = manifestPatch.DeepClone();
        using var s = new Utf8(src);
        using var d = new Utf8(dst);
        using var o = new Utf8(opts.ToJsonString());
        IntPtr err = default;
        var p = Native.rai_model_convert(s.Ptr, d.Ptr, o.Ptr, &err);
        return p == IntPtr.Zero ? throw RaiEngine.Error(err) : JsonNode.Parse(Native.Take(p)!)!;
    }

    /// <summary>Manifest and tensor index of a model file.</summary>
    public static JsonNode Inspect(string path)
    {
        Native.EnsureResolver();
        using var s = new Utf8(path);
        IntPtr err = default;
        var p = Native.rai_model_inspect(s.Ptr, &err);
        return p == IntPtr.Zero ? throw RaiEngine.Error(err) : JsonNode.Parse(Native.Take(p)!)!;
    }

    /// <summary>Write a randomly initialized model (preset or manifest).</summary>
    public static JsonNode Init(string path, string preset = "tiny-text", int seed = 0)
    {
        Native.EnsureResolver();
        using var s = new Utf8(path);
        using var o = new Utf8(new JsonObject { ["preset"] = preset, ["seed"] = seed }.ToJsonString());
        IntPtr err = default;
        var p = Native.rai_model_init(s.Ptr, o.Ptr, &err);
        return p == IntPtr.Zero ? throw RaiEngine.Error(err) : JsonNode.Parse(Native.Take(p)!)!;
    }
}
