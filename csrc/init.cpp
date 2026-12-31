#pragma once

#include <torch/library.h>
#include "include/engine.h"

void initEngine() {
    OpenGlEngine& openGlEngine = OpenGlEngine::get();
    openGlEngine.init();
}

TORCH_LIBRARY(torch_opengl, m){
    m.def("init_engine() -> ()", &initEngine);
}