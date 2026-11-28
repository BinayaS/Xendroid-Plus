#version 450
// Clean-room swapchain present pre-rotation vertex shader for XenDroid Plus.
// Emits a 4-vertex triangle strip in physical swapchain NDC while mapping UVs
// to compensate for VkSurfaceTransformFlagBitsKHR (0/90/180/270 deg).

layout(push_constant) uniform PresentPreRotateConstants {
  vec4 rect_ndc;      // (x_ndc, y_ndc, width_ndc, height_ndc) in physical swapchain NDC
  vec4 uv_origin_du;  // xy = uv at physical quad corner (0,0), zw = uv delta for +s.x
  vec4 uv_dv_dither;  // xy = uv delta for +s.y, z = dither scale (0 or 1/255), w = 0
} pc;

layout(location = 0) out vec2 out_uv;

void main() {
  vec2 corner = vec2(float(gl_VertexIndex & 1), float((gl_VertexIndex >> 1) & 1));
  gl_Position = vec4(pc.rect_ndc.xy + corner * pc.rect_ndc.zw, 0.0, 1.0);
  out_uv = pc.uv_origin_du.xy + corner.x * pc.uv_origin_du.zw +
           corner.y * pc.uv_dv_dither.xy;
}
