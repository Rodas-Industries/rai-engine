using System.Text.Json.Nodes;
using Rai;
using Xunit;

public class EngineTests
{
    private static string Model()
    {
        var p = Path.Combine(Path.GetTempPath(), $"rai-cs-{Environment.ProcessId}.rai");
        if (!File.Exists(p)) RaiModels.Init(p, "tiny-omni", 5);
        return p;
    }

    [Fact]
    public void RunsTasksAndStreams()
    {
        using var e = new RaiEngine("""{"device": {"mode": "cpu"}}""");
        var info = e.LoadModel("main", Model());
        Assert.Contains("chat", info["tasks"]!.AsArray().Select(t => (string)t!));
        var tokens = 0;
        var res = e.Run("completion", new JsonObject { ["prompt"] = "abc", ["max_tokens"] = 6, ["seed"] = 1 },
            ev => { tokens++; return true; });
        Assert.True((int)res["usage"]!["completion_tokens"]! <= 6);
        var ex = Assert.Throws<RaiException>(() => e.Run("does_not_exist"));
        Assert.Equal("not_found", ex.Code);
        var cancelled = e.Run("completion", new JsonObject { ["prompt"] = "x", ["max_tokens"] = 50, ["temperature"] = 1.0, ["seed"] = 3 },
            _ => false);
        Assert.Equal("cancelled", (string?)cancelled["finish_reason"]);
    }

    [Fact]
    public async Task StreamAsyncEndsWithResult()
    {
        using var e = new RaiEngine("""{"device": {"mode": "cpu"}}""");
        e.LoadModel("main", Model());
        JsonNode? last = null;
        await foreach (var ev in e.StreamAsync("completion", new JsonObject { ["prompt"] = "a", ["max_tokens"] = 4, ["seed"] = 2 }))
            last = ev;
        Assert.Equal("result", (string?)last!["type"]);
    }
}

public class PipelineTests
{
    [Fact]
    public void ManagedPipelineRunsAsTask()
    {
        var model = Path.Combine(Path.GetTempPath(), $"rai-cs-pipe-{Environment.ProcessId}.rai");
        RaiModels.Init(model, "tiny-omni", 2);
        using var e = new RaiEngine("""{"device": {"mode": "cpu"}, "tasks": {"cs_bot": {"kind": "plugin", "plugin": "cs", "config": {"k": 3}}}}""");
        e.LoadModel("main", model);
        e.RegisterPipeline("cs", (ctx, req) =>
        {
            var h = ctx.Hidden("Goal: {goal}", req);
            var score = ctx.Head("rerank_head", h)[0];
            var (lp, n) = ctx.LogProb(" jump", "Goal: {goal}", req);
            var step = ctx.Task("completion", new JsonObject { ["prompt"] = "go", ["max_tokens"] = 2, ["seed"] = 1 });
            return new JsonObject { ["k"] = ctx.Config()["k"]!.DeepClone(), ["score"] = score, ["lp"] = lp, ["n"] = n, ["step"] = step["text"]!.DeepClone() };
        });
        var out1 = e.Run("cs_bot", new JsonObject { ["goal"] = "maison" });
        Assert.Equal(3, (int)out1["k"]!);
        Assert.True((float)out1["lp"]! < 0);
        e.RegisterPipeline("boom", (_, _) => throw new InvalidOperationException("kaput"));
        var ex = Assert.Throws<RaiException>(() => e.Run("boom"));
        Assert.Contains("kaput", ex.Message);
        e.UnregisterPipeline("boom");
        Assert.Equal("not_found", Assert.Throws<RaiException>(() => e.Run("boom")).Code);
    }
}
