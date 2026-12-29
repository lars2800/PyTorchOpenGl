#pragma once

#include <glad/gl.h>
#include <GLFW/glfw3.h>

class OpenGlEngine {
    public:
        static OpenGlEngine& get();
        
        void init();
        void terminate();
        GLuint createShaderBuffer(size_t nbytes);

    private:
        GLFWwindow* window = nullptr;

        OpenGlEngine() = default;
        OpenGlEngine(const OpenGlEngine&) = delete;
        OpenGlEngine& operator=(const OpenGlEngine&) = delete;
};