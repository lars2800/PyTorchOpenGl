#pragma once

#include <glad/gl.h>
#include <GLFW/glfw3.h>

class OpenGlEngine {
    public:
        static OpenGlEngine& get();
        
        void init();
        void terminate();

        GLuint createShaderBuffer(size_t nbytes);
        void* mapShaderBuffer(GLuint buffer);
        void unmapShaderBuffer(GLuint buffer);
        void deleteShaderBuffer(GLuint buffer);

    private:
        GLFWwindow* window = nullptr;

        OpenGlEngine() = default;
        OpenGlEngine(const OpenGlEngine&) = delete;
        OpenGlEngine& operator=(const OpenGlEngine&) = delete;
};