#pragma once

#include <string>
#include <vector>

class ComputeShader {
    public:
    unsigned int shader = 0;
    std::string name;

    ComputeShader(std::string path, std::string name);

    // Prevent copying
    ComputeShader(const ComputeShader&) = delete;
    ComputeShader& operator=(const ComputeShader&) = delete;

    // Allow moving
    ComputeShader(ComputeShader&& other) noexcept;
    ComputeShader& operator=(ComputeShader&& other) noexcept;

    ~ComputeShader();
};

class ShaderManager {
    public:
    static ShaderManager& get();

    std::vector<ComputeShader> shaders{};

    ComputeShader& getShader(const std::string& name);

    std::string getShaderPath(const std::string& name) const;
};