#pragma once

#include "engine.h"

#include <iostream>
#include <stdexcept>

#include <glad/gl.h>
#include <GLFW/glfw3.h>

OpenGlEngine& OpenGlEngine::get() {
    static OpenGlEngine instance;
    return instance;
}

void OpenGlEngine::init() {
    // Initialize glfw
    if (!glfwInit()){
        throw std::runtime_error("Failed to initialaze Glfw!");
    }

    // Set window hints
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE); // We ae only doing compute we don't need a visible window

    // Create invisible window
    this->window = glfwCreateWindow( 1, 1, "Compute", nullptr, nullptr );
    if ( this->window == nullptr ){
        glfwTerminate();
        throw std::runtime_error("Failed to create Glfw window");
    }
}

GLuint OpenGlEngine::createShaderBuffer(size_t nbytes){
    GLuint buffer;
    glGenBuffers(1, &buffer);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER, nbytes, nullptr, GL_DYNAMIC_DRAW );
    return buffer;
}

void OpenGlEngine::terminate() {
    // Release OpenGL resources here
}