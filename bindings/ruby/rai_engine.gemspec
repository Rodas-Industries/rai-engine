Gem::Specification.new do |s|
  s.name        = "rai_engine"
  s.version     = "0.1.0"
  s.summary     = "Ruby bindings for rai-engine (multimodal transformer inference engine)"
  s.authors     = ["Rodas Industries"]
  s.license     = "MIT"
  s.homepage    = "https://github.com/Rodas-Industries/rai-engine"
  s.files       = Dir["lib/**/*.rb"]
  s.required_ruby_version = ">= 3.0"
  s.add_dependency "ffi", "~> 1.16"
  s.add_development_dependency "minitest", "~> 5.0"
end
