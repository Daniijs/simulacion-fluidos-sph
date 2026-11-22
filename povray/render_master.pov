#version 3.7;
// Master POV-Ray file for batch-rendering simulated frames.

#declare FrameNum = frame_number;
#declare FileName = concat("../output/pov_frames/render_", str(FrameNum, -4, 0), ".pov")

#debug concat("Rendering: ", FileName, "\n")

#include FileName
