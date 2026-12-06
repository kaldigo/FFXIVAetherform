using System.Numerics;
using System.Text;
using System.Text.Json;
using Aetherform;

void Check(bool value,string message) { if (!value) throw new Exception(message); }
void Reject(Action action,string message) { try { action(); } catch (InvalidDataException) { return; } throw new Exception(message); }
var shader=new OverlayDefinition{Id="marks",Name="Marks",Method=OverlayMethod.Shader,Colors=new(){["Hair"]="Hair",["Highlights"]="Highlights",["Sun"]="#956556"}};
Check(shader.ResolveColor(new(){Color="Hair"}).W==1,"Hair binding lost");
Check(shader.ResolveColor(new(){Color="Highlights"}).W==2,"Highlight binding lost");
Check(shader.ResolveColor(new(){Color="Custom",Custom="#FFFFFF"})==new Vector4(1,1,1,0),"Custom color is not independent");
Reject(()=>shader.ResolveColor(new(){Color="Custom",Custom="invalid"}),"Invalid custom colour accepted");
var classic=new OverlayDefinition{Method=OverlayMethod.Texture,Name="Classic",Colors=new(){["Preset"]="#956556"}};
Check(!classic.ColorChoices.Contains("Custom"),"Classic overlays offer custom colours");
Reject(()=>classic.ResolveColor(new(){Color="Custom"}),"Classic custom colour accepted");
Check(!AppearanceTarget.Includes(AppearanceScope.Off,true,true),"Off includes self");
Check(AppearanceTarget.Includes(AppearanceScope.Self,true,true)&&!AppearanceTarget.Includes(AppearanceScope.Self,false,true),"Self leaks to others");
Check(AppearanceTarget.Includes(AppearanceScope.Everyone,false,true),"Everyone excludes NPCs");
Check(!AppearanceTarget.Includes(AppearanceScope.Everyone,false,false),"Non-Miqote targeted");
var old=JsonSerializer.Deserialize<PresetBook>("{\"Items\":{},\"Assignments\":{}}")!;
Check(old.Miqote.Tails==AppearanceScope.Off&&old.Miqote.Ears==AppearanceScope.Off,"Old configuration enables appearance changes");
var preset=new AetherPreset{Overlays=new(){["marks"]=new(){Enabled=true,Color="Custom",Custom="#123456"}}};
var copied=preset.Copy();copied.Overlays["marks"].Custom="#FFFFFF";Check(preset.Overlays["marks"].Custom=="#123456","Copy shares overlay colours");
Guid first=Guid.NewGuid(),second=Guid.NewGuid();
var before=new PresetBook{Items=new(){[preset.Id]=preset},Assignments=new(){[first]=preset.Id,[second]=preset.Id}};
var after=JsonSerializer.Deserialize<PresetBook>(JsonSerializer.Serialize(before))!;after.Items[preset.Id].Overlays["marks"].Custom="#FFFFFF";
Check(PresetPlan.Affected(before,after,[first,second]).Length==2,"Shared preset overlay change misses a collection");
Check(!PresetPlan.BodyChanged(before,after),"Overlay edit unnecessarily rebuilds body/refits");
after.Miqote.Tails=AppearanceScope.Everyone;Check(before.Miqote.Tails==AppearanceScope.Off,"Global scope staging changes applied settings");
byte[] Mask(params byte[] data) => Encoding.ASCII.GetBytes("AFM1").Concat(BitConverter.GetBytes((ushort)2)).Concat(BitConverter.GetBytes((ushort)2)).Concat(data).ToArray();
byte[] texture=AppearanceAssets.MaskTexture([Mask(255,255,255,255),Mask(0,64,128,255)]);
Check(texture[80]==0&&texture[81]==0&&texture[82]==255&&texture[83]==0,"Mask channels were reordered incorrectly");
int mip=BitConverter.ToInt32(texture,32);Check(texture[mip+2]==255&&texture[mip+1]==112&&texture[mip+3]==0,"Mip generation premultiplies mask channels by alpha");
Reject(()=>AppearanceAssets.MaskTexture([Mask(1,2,3,4),new byte[12]]),"Invalid mask accepted");
Reject(()=>AppearanceAssets.MaskTexture([new byte[3]]),"Truncated mask accepted");
byte[] source=Encoding.ASCII.GetBytes("abcdef");
using var patch=new MemoryStream();using(var writer=new BinaryWriter(patch,Encoding.UTF8,true)){writer.Write(0x31504641u);writer.Write(7);writer.Write((byte)0);writer.Write(3);writer.Write(1);writer.Write((byte)1);writer.Write(4);writer.Write(Encoding.ASCII.GetBytes("WXYZ"));}
Check(Encoding.ASCII.GetString(AppearanceAssets.ApplyRecipe(source,patch.ToArray()))=="bcdWXYZ","Recipe reconstruction differs");
byte[] invalid=patch.ToArray();BitConverter.GetBytes(100).CopyTo(invalid,13);Reject(()=>AppearanceAssets.ApplyRecipe(source,invalid),"Out-of-bounds recipe accepted");
Console.WriteLine("Passed colour isolation, legacy/custom rules, scope targeting, old-config defaults, preset copy, mask mip integrity and recipe bounds checks.");

if(args.Length==0)return;
string root=Path.Combine(Path.GetTempPath(),"aetherform-appearance-check-"+Guid.NewGuid().ToString("N"));
try
{
    var assets=new AppearanceAssets(args[0],root);
    byte[] native=File.ReadAllBytes(args[1]);
    uint[] ids=assets.Manifest.Parameters;
    byte[] modified=AppearanceMaterial.Overlay(native,"chara/aetherform/test.tex",assets.Manifest.Sampler,ids,[new(1,0,0,0),new(0,1,0,0),new(0,0,0,-1),new(0,0,0,-1)]);
    int U(byte[] b,int p)=>BitConverter.ToUInt16(b,p);
    int Header(byte[] b)=>16+4*(b[12]+b[13]+b[14])+U(b,8)+b[15]+U(b,6);
    int a=Header(native),b=Header(modified);
    Check(modified[12]==native[12]+1&&U(modified,4)==modified.Length,"Material texture/header counts corrupted");
    Check(U(modified,b)==U(native,a)+64&&U(modified,b+4)==U(native,a+4)+4&&U(modified,b+6)==U(native,a+6)+1,"Material constant or sampler counts corrupted");
    Check(native.AsSpan(a+12,U(native,a+2)*8).SequenceEqual(modified.AsSpan(b+12,U(modified,b+2)*8)),"Native shading keys changed");
    Reject(()=>AppearanceMaterial.Overlay(modified,"chara/test.tex",assets.Manifest.Sampler,ids,new Vector4[4]),"Repeated shader application accepted");
    var clan=new Dictionary<string,OverlayChoice>{{"clan-marks",new(){Enabled=true,Color="Custom",Custom="#123456"}}};
    byte[]? Read(string game)=>game=="shader/sm5/shpk/skin.shpk"?File.ReadAllBytes(args[2]):native;
    var rendered=assets.Overlays(clan,Read);
    Check(rendered.ContainsKey("shader/sm5/shpk/aetherform_skin.shpk")&&!rendered.ContainsKey("shader/sm5/shpk/skin.shpk")&&rendered.Keys.Any(k=>k.EndsWith(".mtrl")),"Clan marks did not generate isolated shader resources");
    var tattoo=new OverlayDefinition{Id="tattoo-test",Name="Tattoo",Method=OverlayMethod.Shader,Colors=new(){["Ink"]="#102030"},Masks=new(assets.Manifest.Overlays[0].Masks)};
    assets.Manifest.Overlays.Add(tattoo);clan[tattoo.Id]=new(){Enabled=true,Color="Ink"};
    var combined=assets.Overlays(clan,Read);
    Check(combined.Count==rendered.Count,"Second overlay replaced or duplicated material bindings");
    Check(combined.Any(p=>p.Key.EndsWith(".mtrl")&&rendered[p.Key]!=p.Value),"Tattoo did not get independent shader constants");
    Check(clan["clan-marks"].Custom=="#123456","Tattoo changed clan-mark colour");
    Reject(()=>assets.Overlays(clan,_=>new byte[20]),"Unsupported game shader accepted");
    var fixedChoice=new Dictionary<string,OverlayChoice>{{"clan-marks",new(){Enabled=true,Color="Moon Two-tone"}}};
    var legacy=assets.Overlays(fixedChoice,_=>throw new Exception("Texture preset should not request a shader"));
    Check(legacy.Count>0&&!legacy.ContainsKey("shader/sm5/shpk/skin.shpk"),"Legacy palette did not preserve original texture path");
    var traditional=new OverlayDefinition{Id="legacy-test",Name="Traditional",Method=OverlayMethod.Texture,TextureOptions=new(){["Preset"]=new(){["chara/aetherform/test-legacy.tex"]=assets.Manifest.Overlays[0].TextureOptions["Moon Two-tone"].First().Value}}};
    assets.Manifest.Overlays.Add(traditional);clan[traditional.Id]=new(){Enabled=true,Color="Preset"};
    var mixed=assets.Overlays(clan,Read);Check(mixed.ContainsKey("chara/aetherform/test-legacy.tex")&&mixed.ContainsKey("shader/sm5/shpk/aetherform_skin.shpk"),"Traditional and shader overlays cannot coexist");
    Console.WriteLine("Passed real catalogue extraction/hashes, native material preservation, custom clan marks, simultaneous independently coloured tattoo layer, shader-version rejection and legacy Moon palette rendering.");
}
finally
{
    if(!Path.GetFullPath(root).StartsWith(Path.GetFullPath(Path.GetTempPath())+"aetherform-appearance-check-",StringComparison.OrdinalIgnoreCase))throw new Exception("Unexpected test directory");
    if(Directory.Exists(root))Directory.Delete(root,true);
}
