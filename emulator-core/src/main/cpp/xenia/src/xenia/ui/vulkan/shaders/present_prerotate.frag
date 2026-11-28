#version 450
// Clean-room swapchain present pre-rotation fragment shader for XenDroid Plus.
// Binds separate sampled image (binding 0) + immutable linear-clamp sampler
// (binding 1) matching VulkanPresenter's guest_output_paint_image_descriptor_set_layout_
// (zero VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).

layout(set = 0, binding = 0) uniform texture2D src_image;
layout(set = 0, binding = 1) uniform sampler src_sampler;

layout(push_constant) uniform PresentPreRotateConstants {
  vec4 rect_ndc;
  vec4 uv_origin_du;
  vec4 uv_dv_dither;  // z = dither scale (0.0 for kBilinear, 1.0/255.0 for kBilinearDither)
} pc;

layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;

void main() {
  vec3 color = textureLod(sampler2D(src_image, src_sampler), in_uv, 0.0).rgb;
  // Interleaved Gradient Noise 8bpc dither when dither_scale > 0.
  float ign = fract(52.9829189 *
                    fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  color = clamp(color + (ign - 0.5) * pc.uv_dv_dither.z, 0.0, 1.0);
  out_color = vec4(color, 1.0);
}
