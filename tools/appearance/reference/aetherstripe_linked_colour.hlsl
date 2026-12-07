cbuffer Material:register(b0) { float4 material[27]; };
cbuffer Customize:register(b1) { float4 customize[4]; };
cbuffer Frame:register(b2) { float4 frame[1]; };
Texture2D<float4> diffuseMap:register(t0);
Texture2D<float4> maskMap:register(t1);
SamplerState normalSampler:register(s0);
float3 main(float2 uv:TEXCOORD0, float3 nativeFaceColor:COLOR0):SV_Target0 {
 float mode=material[26].x;
 float bias=material[16].x+frame[0].w;
 float alpha=maskMap.SampleBias(normalSampler,uv,bias).a * (mode>=0.5);
 float3 ink=lerp(customize[2].rgb,customize[3].rgb,(float)(mode>=1.5));
 float3 base=diffuseMap.SampleBias(normalSampler,uv,bias).rgb;
 float3 multiplier=material[0].rgb;
 float3 colored=ink*base*base*multiplier*multiplier;
 return lerp(nativeFaceColor,colored,alpha);
}
