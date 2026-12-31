#pragma once

#include "include/file.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

std::string FileHandler::readFile(const std::filesystem::path& path)
{
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("File not found: " + path.string());
    }

    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("Invalid file path: " + path.string());
    }

    std::ifstream file(path, std::ios::binary);

    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file: " + path.string());
    }

    std::stringstream buffer;
    buffer << file.rdbuf();

    if (file.bad()) {
        throw std::runtime_error("Failed while reading file: " + path.string());
    }

    return buffer.str();
}