#pragma once

#include <string>
#include <vector>
#include <utility>

#include "include/file.h"
#include "include/engine.h"
#include "include/shader.h"

//
// ComputeShader
//

ComputeShader::ComputeShader(std::string path, std::string name) {
    OpenGlEngine& engine = OpenGlEngine::get();
    std::string source = FileHandler::readFile(path);

    shader = engine.compileComputeShader(source);
    this->name = std::move(name);
}

ComputeShader::ComputeShader(ComputeShader&& other) noexcept : shader(other.shader), name(std::move(other.name)){
    other.shader = 0;
}

ComputeShader& ComputeShader::operator=(ComputeShader&& other) noexcept
{
    if (this != &other)
    {
        // Release the currently owned shader
        if (shader != 0)
            glDeleteProgram(shader);

        // Take ownership of the other shader
        shader = other.shader;
        name = std::move(other.name);

        // Clear the old object
        other.shader = 0;
    }

    return *this;
}

ComputeShader::~ComputeShader() {
    if (shader != 0) {
        OpenGlEngine::get().deleteComputeShader(shader);
    }
}

//
// ShaderManager
//

ShaderManager& ShaderManager::get() {
    static ShaderManager instance;
    return instance;
}

ComputeShader& ShaderManager::getShader(const std::string& name) {
    for (auto& shader : shaders) {
        if (shader.name == name) {
            return shader;
        }
    }

    std::string path = getShaderPath(name);
    shaders.emplace_back(path, name);
    return shaders.back();
}

std::string ShaderManager::getShaderPath(const std::string& name) const {
    return std::string(SHADER_DIR) + "/" + name + ".glsl";
}