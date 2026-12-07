using System.Numerics;
using System.Text.Json;
using System.Security.Cryptography;
using Aetherform;
using Aetherform.Geometry;

string output=Path.GetFullPath(args[0]);Directory.CreateDirectory(output);int checks=0;
void Check(bool value,string reason){if(!value)throw new Exception(reason);checks++;}
void Near(Vector3 a,Vector3 b,string reason)=>Check(Vector3.Distance(a,b)<1e-5,reason+": "+a+" != "+b);
string[] names=["root","child"];int[] parents=[-1,0];float[] pose=[0,0,0,0,0,0,0,1,1,1,1,0, 1,0,0,0,0,0,0,1,1,1,1,0];
var morph=new BodyGeometryMorph{Bones=new(){["child"]=new(){Scaling=new(2,1,1)}}};
var matrices=morph.Matrices(names,parents,pose);
Near(Vector3.Transform(new(2,0,0),matrices["child"]),new(3,0,0),"Scale must use the bone pivot");
Check(matrices["root"]==Matrix4x4.Identity,"An unrelated parent changed");
var turn=new BodyGeometryMorph{Bones=new(){["root"]=new(){Rotation=new(90,0,0)}}};
Near(Vector3.Transform(Vector3.UnitX,turn.Matrices(names,parents,pose)["root"]),-Vector3.UnitZ,"Customise+ X rotation must mean yaw");
turn.Bones["root"].Translation=new(1,0,0);
Near(Vector3.Transform(Vector3.Zero,turn.Matrices(names,parents,pose)["root"]),-Vector3.UnitZ,"Translation must use the edited bone orientation");
morph=new(){Bones=new(){["root"]=new(){Scaling=new(2,1,1)}}};
Check(morph.Matrices(names,parents,pose)["child"]==Matrix4x4.Identity,"Non-propagated edit changed a child");
morph.Bones["root"].PropagateScale=true;
Near(Vector3.Transform(new(2,0,0),morph.Matrices(names,parents,pose)["child"]),new(4,0,0),"Propagated scale did not move the child");
morph.Bones["root"].ChildScalingIndependent=true;morph.Bones["root"].ChildScaling=new(3,1,1);
Near(Vector3.Transform(new(2,0,0),morph.Matrices(names,parents,pose)["child"]),new(6,0,0),"Independent child scaling ignored");
var revision=morph.Revision;morph.Bones["root"].Scaling=new(2.1f,1,1);Check(revision!=morph.Revision,"Changed values reused a cache identity");
var ordered=new BodyGeometryMorph{Bones=new(){["root"]=morph.Bones["root"],["child"]=new()}};
var reordered=new BodyGeometryMorph{Bones=new(){["child"]=new(),["root"]=morph.Bones["root"]}};
Check(ordered.Revision==reordered.Revision,"Dictionary order changes geometry identity");
try{new BodyGeometryMorph{Bones=new(){["root"]=new(){Scaling=new(0,1,1)}}}.Validate();throw new Exception("Zero scale accepted");}catch(InvalidDataException){checks++;}
try{new BodyGeometryMorph{Bones=new(){["missing"]=new(){Scaling=new(2,1,1)}}}.Matrices(names,parents,pose);throw new Exception("Missing bone accepted");}catch(InvalidDataException){checks++;}
var profiles=CustomiseMorphStore.Read(args[1]);Check(profiles.Length>0,"No real saved Customise+ presets imported");
foreach(var item in profiles){item.Morph.Validate();Check(item.Id==item.Morph.SourceId,"Selection identity not retained");}
string sourcePath=Path.GetFullPath(args[2]);byte[] original=File.ReadAllBytes(sourcePath);string sourceHash=Convert.ToHexStringLower(SHA256.HashData(original));
Check(BodyGeometryMorph.Apply(original,new BodyGeometryMorph().Matrices()).AsSpan().SequenceEqual(original),"Disabled/identity morph altered native bytes");
var selected=profiles.First(p=>p.Name=="Aetherform"&&p.Id.StartsWith("profile:"));selected.Morph.Matrices();
var selectedSnapshot=JsonSerializer.Deserialize<BodyGeometryMorph>(JsonSerializer.Serialize(selected.Morph))!;
Check(selectedSnapshot.Revision==selected.Morph.Revision,"Saved bone values do not round-trip");
var files=new Dictionary<string,string>{{"_top",sourcePath}};
var displayed=CustomiseMorphStore.Apply(Path.Combine(output,"cache"),files,selected.Morph);
var fitted=CustomiseMorphStore.Apply(Path.Combine(output,"cache"),files,selectedSnapshot);
Check(displayed["_top"]==fitted["_top"],"Displayed and fitting body diverged");
byte[] changed=File.ReadAllBytes(displayed["_top"]);Check(!changed.AsSpan().SequenceEqual(original),"Real preset did not morph the body");
var bodyInputs=new Dictionary<string,string>{{"_top",sourcePath},{"_dwn",args.Length>3?Path.GetFullPath(args[3]):sourcePath}};
var morphTargets=CustomiseMorphStore.Apply(Path.Combine(output,"cache"),bodyInputs,selected.Morph);
string Resolved(IReadOnlyDictionary<string,string> targets,string game)=>targets.FirstOrDefault(p=>game==VanillaToAetherform.Bare(p.Key)).Value??game;
Check(!VanillaToAetherform.Supplies("_top",801,bodyInputs,game=>Resolved(morphTargets,game)),"Regression setup did not reproduce original-path rejection of a morphed body");
var refitTargets=CustomiseMorphStore.RefitTargets(Path.Combine(output,"cache"),bodyInputs,selected.Morph,801,game=>Resolved(morphTargets,game));
Check(refitTargets!=null&&refitTargets["_top"]==displayed["_top"]&&refitTargets["_dwn"]==morphTargets["_dwn"],"Active Customise+ body was rejected before refit capture or the solver target differs from display");
Check(CustomiseMorphStore.RefitTargets(Path.Combine(output,"cache"),bodyInputs,null,801,game=>Resolved(bodyInputs,game))!=null,"Unmorphed AF body stopped being recognized");
Check(CustomiseMorphStore.RefitTargets(Path.Combine(output,"cache"),bodyInputs,selected.Morph,801,game=>game==VanillaToAetherform.Bare("_top")?Path.Combine(output,"cache","unrelated-body.mdl"):Resolved(morphTargets,game))==null,"An unrelated body override was accepted as the active AF morph");
Check(CustomiseMorphStore.RefitTargets(Path.Combine(output,"cache"),bodyInputs,selected.Morph,801,game=>game==VanillaToAetherform.Bare("_top",801)?Path.Combine(output,"racial-body-override.mdl"):Resolved(morphTargets,game))==null,"A race-specific body override bypassed target protection");
Check(sourceHash==Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(sourcePath))),"Original AF model was changed");
RuntimeSource.Inspect(sourcePath,Path.Combine(output,"original"));RuntimeSource.Inspect(displayed["_top"],Path.Combine(output,"morphed"));
using var before=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(output,"original/snapshot.json")));
using var after=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(output,"morphed/snapshot.json")));
Check(before.RootElement.GetProperty("tables").GetRawText()==after.RootElement.GetProperty("tables").GetRawText(),"Native metadata, materials, bones or shapes changed");
var a=before.RootElement.GetProperty("levels")[0].GetProperty("meshes").EnumerateArray().ToArray();
var b=after.RootElement.GetProperty("levels")[0].GetProperty("meshes").EnumerateArray().ToArray();Check(a.Length==b.Length,"Mesh count changed");
int moved=0;
for(int i=0;i<a.Length;i++)
{
    Check(a[i].GetRawText()==b[i].GetRawText(),"Native declarations, topology or palette changed");
    int count=a[i].GetProperty("vertexCount").GetInt32(),idx=a[i].GetProperty("indexOffset").GetInt32(),length=2*a[i].GetProperty("indexCount").GetInt32();
    Check(original.AsSpan(idx,length).SequenceEqual(changed.AsSpan(idx,length)),"Index buffer changed");
    foreach(var f in a[i].GetProperty("fields").EnumerateArray())
    {
        int usage=f.GetProperty("usage").GetInt32(),at=f.GetProperty("offset").GetInt32(),stride=f.GetProperty("stride").GetInt32(),type=f.GetProperty("type").GetInt32();
        int bytes=type switch{0=>4,1=>8,2=>12,3=>16,5 or 8=>4,13=>4,14=>8,17=>8,_=>throw new Exception("Add independent format verification for native type "+type)};
        for(int v=0;v<count;v++)
        {
            if(usage is 0 or 3 or 6){if(usage==0&&!original.AsSpan(at+v*stride,bytes).SequenceEqual(changed.AsSpan(at+v*stride,bytes)))moved++;continue;}
            Check(original.AsSpan(at+v*stride,bytes).SequenceEqual(changed.AsSpan(at+v*stride,bytes)),"UV/weight/colour field changed");
        }
    }
}
Check(moved>0,"No changed positions found independently");
if(args.Length>3)
{
    var targets=CustomiseMorphStore.Apply(Path.Combine(output,"cache"),new Dictionary<string,string>{{"_top",sourcePath},{"_dwn",Path.GetFullPath(args[3])}},selected.Morph);
    string inspect=Path.Combine(output,"inspect-bodies.json");
    File.WriteAllText(inspect,JsonSerializer.Serialize(new{targets,legOptions=new[]{"Hip Dips","Soft Butt"},output=Path.Combine(output,"native-bodies.json")}));
    AnalyzedWriter.InspectBodies(inspect);
    Check(File.Exists(Path.Combine(output,"native-bodies.json")),"Morphed native body target could not be inspected");
}
File.WriteAllText(Path.Combine(output,"report.json"),JsonSerializer.Serialize(new{checks,selected.Name,selected.Id,movedVertices=moved,
    sourceHash,displayAndFittingBodyIdentical=true,nativeTopologyUvAndWeightsPreserved=true,sourceModelUnchanged=true,published=false},new JsonSerializerOptions{WriteIndented=true}));
Console.WriteLine($"Passed {checks} checks; {moved} real AF vertices morphed; display and refit targets identical.");
