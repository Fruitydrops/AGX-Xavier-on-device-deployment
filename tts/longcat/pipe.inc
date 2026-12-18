            if (std::getenv("FF_LONGCAT_PIPE")) {
                FILE *wire = fdopen(3, "wb");
                if (!wire) throw std::runtime_error("Missing PCM output fd");
                std::string line;
                while (std::getline(std::cin,line)) {
                    auto value = engine::io::json::parse(line);
                    std::vector<int16_t> pcm;
                    if (!value.is_null()) {
                        request.text_input = engine::runtime::Transcript{value.as_string(), "zh"};
                        auto item = offline->run(request);
                        const auto &a = item.audio_output.value();
                        if (a.channels!=1 || a.sample_rate!=24000 || a.samples.empty())
                            throw std::runtime_error("invalid output");
                        pcm.reserve(a.samples.size());
                        for(float x : a.samples) {
                            if (!std::isfinite(x)) throw std::runtime_error("nonfinite output");
                            pcm.push_back(static_cast<int16_t>(std::lround(std::clamp(x,-1.f,1.f)*32767.f)));
                        }
                    }
                    uint32_t bytes=pcm.size()*2;
                    if (fwrite(&bytes,4,1,wire)!=1 || (bytes && fwrite(pcm.data(),1,bytes,wire)!=bytes) || fflush(wire))
                        throw std::runtime_error("PCM pipe failed");
                }
                return 0;
            }
