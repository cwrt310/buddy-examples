add_custom_target(fastdepth-verify
  COMMAND "${CMAKE_COMMAND}" -E env python "${CMAKE_CURRENT_LIST_DIR}/check_resize.py"
  COMMENT "Check FastDepth CPU forward and all five nearest-neighbor Resize stages"
  VERBATIM)
