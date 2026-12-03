# frozen_string_literal: true

require "ffi"
require "json"

# Ruby bindings for rai-engine through its C ABI.
module RaiEngine
  MAX_TOKENS_PER_CHUNK = 5_410_000

  class Error < StandardError
    attr_reader :code

    def initialize(code, message)
      @code = code
      super("[#{code}] #{message}")
    end
  end

  # Raw FFI surface (see crates/rai-ffi/include/rai.h).
  module Native
    extend FFI::Library

    def self.library_path
      return ENV["RAI_ENGINE_LIB"] if ENV["RAI_ENGINE_LIB"]

      name = FFI::Platform.windows? ? "rai_engine.dll" : (FFI::Platform.mac? ? "librai_engine.dylib" : "librai_engine.so")
      root = File.expand_path("../../..", __dir__)
      [File.join(root, "target", "release", name), File.join(root, "target", "debug", name)].find { |p| File.exist?(p) } || name
    end

    ffi_lib library_path

    callback :event_cb, %i[pointer string], :int
    attach_function :rai_version, [], :string
    attach_function :rai_string_free, [:pointer], :void
    attach_function :rai_engine_new, %i[string pointer], :pointer
    attach_function :rai_engine_free, [:pointer], :void
    attach_function :rai_engine_load_model, %i[pointer string string string pointer], :pointer
    attach_function :rai_engine_unload_model, %i[pointer string pointer], :int
    attach_function :rai_engine_rename_model, %i[pointer string string pointer], :int
    attach_function :rai_engine_info, %i[pointer pointer], :pointer
    attach_function :rai_engine_run, %i[pointer string string event_cb pointer pointer], :pointer, blocking: true
    attach_function :rai_model_init, %i[string string pointer], :pointer
    attach_function :rai_model_convert, %i[string string string pointer], :pointer
    attach_function :rai_model_inspect, %i[string pointer], :pointer
  end

  module_function

  def take(ptr)
    return nil if ptr.null?

    ptr.read_string.force_encoding(Encoding::UTF_8)
  ensure
    Native.rai_string_free(ptr) unless ptr.null?
  end

  def call_json
    err = FFI::MemoryPointer.new(:pointer)
    res = yield err
    raise error_from(err.read_pointer) if res.null?

    JSON.parse(take(res))
  end

  def error_from(ptr)
    json = take(ptr)
    return Error.new("unknown", "native call failed") unless json

    e = JSON.parse(json)
    Error.new(e["code"], e["message"])
  rescue JSON::ParserError
    Error.new("unknown", json)
  end

  def version = Native.rai_version

  def init_model(path, preset: "tiny-text", seed: 0)
    call_json { |err| Native.rai_model_init(path, JSON.generate(preset: preset, seed: seed), err) }
  end

  def convert(src, dst, dtype: "q8_0")
    call_json { |err| Native.rai_model_convert(src, dst, JSON.generate(dtype: dtype), err) }
  end

  def inspect_model(path)
    call_json { |err| Native.rai_model_inspect(path, err) }
  end

  # A rai-engine instance (thread-safe).
  class Engine
    def initialize(config = {})
      err = FFI::MemoryPointer.new(:pointer)
      ptr = Native.rai_engine_new(JSON.generate(config), err)
      raise RaiEngine.error_from(err.read_pointer) if ptr.null?

      @ptr = FFI::AutoPointer.new(ptr, Native.method(:rai_engine_free))
    end

    def load_model(name, path, options = nil)
      RaiEngine.call_json { |err| Native.rai_engine_load_model(@ptr, name, path.to_s, options && JSON.generate(options), err) }
    end

    def unload_model(name)
      err = FFI::MemoryPointer.new(:pointer)
      raise RaiEngine.error_from(err.read_pointer) unless Native.rai_engine_unload_model(@ptr, name, err).zero?
    end

    def rename_model(from, to)
      err = FFI::MemoryPointer.new(:pointer)
      raise RaiEngine.error_from(err.read_pointer) unless Native.rai_engine_rename_model(@ptr, from, to, err).zero?
    end

    def info
      RaiEngine.call_json { |err| Native.rai_engine_info(@ptr, err) }
    end

    # Run a task; the block (optional) receives streaming events and returns
    # false to cancel.
    def run(task, request = {}, &on_event)
      cb = if on_event
             proc { |_user, ev| on_event.call(JSON.parse(ev)) == false ? 1 : 0 }
           end
      RaiEngine.call_json { |err| Native.rai_engine_run(@ptr, task, JSON.generate(request), cb, nil, err) }
    end
  end
end
