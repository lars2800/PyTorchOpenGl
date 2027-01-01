#pragma once

#include <string>
#include <vector>
#include <mutex>
#include <cstddef>

#include <glad/gl.h>
#include <GLFW/glfw3.h>

class OpenGlEngine {
    public:
        static OpenGlEngine& get();
        
        void init();
        void terminate();

        GLuint createShaderBuffer(size_t nbytes);
        void deleteShaderBuffer(GLuint buffer);
        void* mapShaderBuffer(GLuint buffer);
        void unmapShaderBuffer(GLuint buffer);
        void uploadBuffer(GLuint buffer, size_t offset, size_t nbytes, const void* data);
        void readBuffer(GLuint buffer, size_t offset, size_t nbytes, void* destination);
        void bindShaderBuffer(GLuint buffer,int location);
        

        unsigned int compileComputeShader(std::string source);
        void useComputeShader(unsigned int shader);
        void deleteComputeShader(unsigned int shader);
        void setComputeUniform(unsigned int shader, const std::string &name, bool value);
        void setComputeUniform(unsigned int shader, const std::string &name, int value);
        void setComputeUniform(unsigned int shader, const std::string &name, float value);
        void dispatchComputeShader(unsigned int groupsx, unsigned int groupsy, unsigned int groupsz);

    private:
        GLFWwindow* window = nullptr;

        std::vector<std::byte> stagingBuffer_;
        std::mutex stagingMutex_;
        void ensureStagingCapacity(size_t nbytes);

        OpenGlEngine() = default;
        OpenGlEngine(const OpenGlEngine&) = delete;
        OpenGlEngine& operator=(const OpenGlEngine&) = delete;
};