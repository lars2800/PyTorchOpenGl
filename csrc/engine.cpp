
#pragma once

#include "include/engine.h"

#include <stdexcept>
#include <string>

#include <glad/gl.h>
#include <GLFW/glfw3.h>

//
// Main engine system
//

OpenGlEngine& OpenGlEngine::get() {
    static OpenGlEngine instance;
    return instance;
}

void OpenGlEngine::init() {
    // Initialize GLFW
    if (!glfwInit()) {
        throw std::runtime_error("Failed to initialize GLFW!");
    }

    // Set window hints
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);

    // Create invisible window
    window = glfwCreateWindow(1, 1, "Compute", nullptr, nullptr);

    if (window == nullptr) {
        glfwTerminate();
        throw std::runtime_error("Failed to create GLFW window");
    }

    // Set context and initialize GLAD
    glfwMakeContextCurrent(window);

    if (!gladLoadGL(glfwGetProcAddress)) {
        glfwDestroyWindow(window);
        window = nullptr;
        glfwTerminate();
        throw std::runtime_error("Failed to load OpenGL");
    }
}

void OpenGlEngine::terminate() {
    if (window != nullptr) {
        glfwDestroyWindow(window);
        window = nullptr;
    }

    glfwTerminate();
}

//
// Shader buffers
//

GLuint OpenGlEngine::createShaderBuffer(size_t nbytes) {
    GLuint buffer;
    glGenBuffers(1, &buffer);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER, nbytes, nullptr, GL_DYNAMIC_DRAW);
    return buffer;
}

void OpenGlEngine::uploadBuffer(GLuint buffer, size_t offset, size_t nbytes, const void* source){
    if (nbytes == 0) return;

    // Use staging buffer
    std::lock_guard lock(stagingMutex_);
    ensureStagingCapacity(nbytes);

    // Copy from source to staging buffer
    std::memcpy(
        stagingBuffer_.data(),
        source,
        nbytes
    );

    // Copy from staging buffer into GPU memory
    glNamedBufferSubData(
        buffer,
        static_cast<GLintptr>(offset),
        static_cast<GLsizeiptr>(nbytes),
        stagingBuffer_.data()
    );
}

void OpenGlEngine::readBuffer(GLuint buffer, size_t offset, size_t nbytes, void* destination) {
    if (nbytes == 0){ return; }

    // Use staging buffer
    std::lock_guard lock(stagingMutex_);
    ensureStagingCapacity(nbytes);

    // Retrieve GPU memory ( synchronous )
    glGetNamedBufferSubData(
        buffer,
        static_cast<GLintptr>(offset),
        static_cast<GLsizeiptr>(nbytes),
        stagingBuffer_.data()
    );

    // Copy from staging buffer into destennation
    std::memcpy(
        destination,
        stagingBuffer_.data(),
        nbytes
    );
}

void OpenGlEngine::ensureStagingCapacity(size_t nbytes) {
    if (stagingBuffer_.size() < nbytes) {
        stagingBuffer_.resize(nbytes);
    }
}

void* OpenGlEngine::mapShaderBuffer(GLuint buffer) {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    void* mappedPtr = glMapBuffer(GL_SHADER_STORAGE_BUFFER, GL_READ_WRITE);

    if (mappedPtr == nullptr) {
        throw std::runtime_error("OpenGL buffer mapping failed");
    }

    return mappedPtr;
}

void OpenGlEngine::bindShaderBuffer(GLuint buffer, int location) {
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, location, buffer);
}

void OpenGlEngine::unmapShaderBuffer(GLuint buffer) {
    if (buffer != 0) {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    }
}

void OpenGlEngine::deleteShaderBuffer(GLuint buffer) {
    if (buffer != 0) {
        glDeleteBuffers(1, &buffer);
    }
}

//
// Compute Shaders
//

unsigned int OpenGlEngine::compileComputeShader(std::string source) {
    unsigned int shader = glCreateShader(GL_COMPUTE_SHADER);

    // Read source
    const char* sourceC = source.c_str();
    GLint length = static_cast<GLint>(source.length());
    glShaderSource(shader, 1, &sourceC, &length);

    // Compile shader
    GLint success;
    glCompileShader(shader);
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);

    if (!success) {
        char infoLog[1024];
        glGetShaderInfoLog(shader, 1024, nullptr, infoLog);
        glDeleteShader(shader);
        throw std::runtime_error(
            "Shader compilation error:\n" + std::string(infoLog)
        );
    }

    // Compile shader program
    unsigned int program = glCreateProgram();
    glAttachShader(program, shader);
    glLinkProgram(program);

    glGetProgramiv(program, GL_LINK_STATUS, &success);

    glDeleteShader(shader);

    if (!success) {
        char infoLog[1024];
        glGetProgramInfoLog(program, 1024, nullptr, infoLog);
        glDeleteProgram(program);
        throw std::runtime_error(
            "Shader linking error:\n" + std::string(infoLog)
        );
    }

    return program;
}

void OpenGlEngine::setComputeUniform(unsigned int shader, const std::string& name, bool value) {
    glUniform1i(glGetUniformLocation(shader, name.c_str()), static_cast<int>(value));
}

void OpenGlEngine::setComputeUniform(unsigned int shader, const std::string& name, int value) {
    glUniform1i(glGetUniformLocation(shader, name.c_str()), value);
}

void OpenGlEngine::setComputeUniform(unsigned int shader, const std::string& name, float value) {
    glUniform1f(glGetUniformLocation(shader, name.c_str()), value);
}

void OpenGlEngine::useComputeShader(unsigned int shader) {
    glUseProgram(shader);
}

void OpenGlEngine::dispatchComputeShader(unsigned int groupsx,unsigned int groupsy,unsigned int groupsz) {
    glDispatchCompute(
        static_cast<GLuint>(groupsx),
        static_cast<GLuint>(groupsy),
        static_cast<GLuint>(groupsz)
    );

    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

void OpenGlEngine::deleteComputeShader(unsigned int shader) {
    if (shader != 0) {
        glDeleteProgram(shader);
    }
}
