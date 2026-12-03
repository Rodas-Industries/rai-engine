# frozen_string_literal: true

require "minitest/autorun"
require "tmpdir"
require_relative "../lib/rai_engine"

class EngineTest < Minitest::Test
  def test_run
    Dir.mktmpdir do |dir|
      path = File.join(dir, "m.rai")
      RaiEngine.init_model(path, preset: "tiny-omni", seed: 1)
      e = RaiEngine::Engine.new(device: { mode: "cpu" })
      e.load_model("main", path)
      n = 0
      out = e.run("completion", prompt: "ruby", max_tokens: 4, seed: 1) { |_ev| n += 1 }
      assert_equal "completion", out["task"]
      err = assert_raises(RaiEngine::Error) { e.run("nope") }
      assert_equal "not_found", err.code
    end
  end
end
