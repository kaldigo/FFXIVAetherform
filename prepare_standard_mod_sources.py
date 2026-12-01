"""Apply checked standard-publication overrides to the read-only sibling source."""
import argparse,re
from pathlib import Path

def once(text,old,new):
    if text.count(old)!=1:raise ValueError('Standard mod integration source changed: '+old[:120])
    return text.replace(old,new,1)

def standalone(source,output):
    text=Path(source).read_text()
    text=text.replace('// Clone manifests rather than reconstructing option groups. Unknown metadata,\n// IMC edits, combining containers, priorities and option IDs survive unchanged.','// Read source manifests losslessly; publish selected appearance through the\n// shared Sizes/Options contract instead of cloning source option menus.')
    text=once(text,'Prefix+Hash(Path.GetFullPath(source))[..12]+" "+Hash(shape+revision)[..16]','Prefix+Hash(Path.GetFullPath(source))[..12]')
    start=text.index('    public static void Build(')
    if re.search(r'^    (?:public|private|internal|protected) ',text[start+len('    public static void Build('):],re.M):
        raise ValueError('Standalone Build is no longer the last member; update the checked publication override')
    text=text[:start]+'''    public static void Build(string source,string destination,string shape,string revision,
        Dictionary<string,List<string>> selected,Func<Model,byte[]> convert,CancellationToken token=default,Action<JsonObject>? augment=null,string? size=null)
        => StandardStandalonePublisher.Build(source,destination,shape,revision,selected,convert,token,augment,
            size??throw new InvalidDataException("A standard standalone export requires its AF size label"));
}
'''
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    if not output.exists() or output.read_text()!=text:output.write_text(text)

def equip(text):
    start=text.index('    private static string Option(');end=text.index('    private bool SyncOptions(',start)
    text=text[:start]+'''    private static string Option(string preset,string shape,string slot,string revision,bool family=false) =>
        RefitModLayout.SizeFromPreset(preset);

'''+text[end:]
    pairs=[
      ('var input=FamilySource(root,originalDirectory,path,true,active);','var sourceSettings=metadata.TryGetProperty("AetherformLayoutVersion",out _)?RefitModLayout.SourceSettings(metadata):active;\n                    var input=FamilySource(root,originalDirectory,path,true,sourceSettings);'),
      ('if(input!=null && (metadata.GetProperty("AetherformShape").GetString()!=shape ||\n                        metadata.GetProperty("AetherformRevision").GetString()!=input.Revision))','if(input!=null && !RefitModLayout.HasSize(metadata,RefitModLayout.SizeFromPreset(preset),shape,input.Revision,Path.Combine(root,directory)))'),
      ('"standalone-shader-weights-v5|"','"standalone-standard-layout-v2|"'),
      ('},token,meta=>variants.Append(meta,family.Directory,request.Custom));','},token,meta=>variants.Append(meta,family.Directory,request.Custom),RefitModLayout.Size(request.ChestOption,request.LegOption,request.LegOptions));'),
      ('if (group.GetProperty("Name").GetString() != "Fit") continue;','if (group.GetProperty("Name").GetString() != RefitModLayout.Sizes || !RefitModLayout.HasSize(meta,option,shape,revision)) continue;'),
      ('current?.Item3.GetValueOrDefault("Fit")','current?.Item3.GetValueOrDefault(RefitModLayout.Sizes)'),
      ('InvokeFunc(collection,dir,"","Fit",option)','InvokeFunc(collection,dir,"",RefitModLayout.Sizes,option)'),
      ('bool added = GarmentFit.SaveEditable(','bool added = RefitModLayout.SaveVanilla('),
      ('option,snapshot.Preset,targets,File.Exists(legacy) ? legacy : fit.Model);','option,snapshot.Preset,targets,File.Exists(legacy) ? legacy : fit.Model,snapshot.Shape,item.Revision);'),
      ('added|=CustomFitOptions.SaveVanilla(','added|=RefitModLayout.SaveCustom('),
      ('var settings=CustomFitOptions.Selections(StandaloneRefit.ReadManifest(Path.Combine(snapshot.Root,directory)),export.Source.Settings,snapshot.Custom);','var previousSettings=collectionSettings.GetValueOrDefault(directory).Options??export.Source.Settings;\n        var settings=CustomFitOptions.Selections(StandaloneRefit.ReadManifest(Path.Combine(snapshot.Root,directory)),previousSettings,snapshot.Custom);\n        settings[RefitModLayout.Sizes]=[RefitModLayout.Size(snapshot.ChestOption,snapshot.LegOption,snapshot.LegOptions)];'),
      ('        PlaceFamilyMod(snapshot.Root,directory);','        else Ok(pi.GetIpcSubscriber<string,string,int>("Penumbra.ReloadMod.V5").InvokeFunc(directory,""));\n        PlaceFamilyMod(snapshot.Root,directory);'),
      ('        if(key==synced) return false;','        if(key==synced) return false;\n        foreach(string directory in mods.Keys.Where(d=>d.StartsWith(StandaloneRefit.Prefix,StringComparison.Ordinal)))\n            changed|=SyncStandaloneSize(root,collection,directory,shape,preset);'),
    ]
    for old,new in pairs:text=once(text,old,new)
    method='''    private bool SyncStandaloneSize(string root,Guid collection,string directory,string? shape,string? preset)
    {
        if(shape==null||preset==null||!collectionSettings.GetValueOrDefault(directory).Enabled||ProtectedOverride(directory))return false;
        string file=Path.Combine(root,directory,"meta.json");if(!File.Exists(file))return false;
        using var doc=JsonDocument.Parse(File.ReadAllBytes(file));var meta=doc.RootElement;
        if(!meta.TryGetProperty("AetherformLayoutVersion",out var layout)||layout.GetInt32()!=RefitModLayout.Version||
            !meta.TryGetProperty("Identifier",out var identifier)||identifier.GetGuid()!=StandaloneRefit.Identity(directory)||
            !meta.TryGetProperty("AetherformRefittedGamePaths",out var paths))return false;
        string original=meta.GetProperty("AetherformSource").GetString()!;
        var path=paths.EnumerateArray().Select(p=>p.GetString()!).FirstOrDefault();if(path==null)return false;
        var source=FamilySource(root,original,path,true,RefitModLayout.SourceSettings(meta));string size=RefitModLayout.SizeFromPreset(preset);
        if(source==null||!RefitModLayout.HasSize(meta,size,shape,source.Revision,Path.Combine(root,directory)))return false;
        if(collectionSettings.GetValueOrDefault(directory).Options?.GetValueOrDefault(RefitModLayout.Sizes)?.FirstOrDefault()==size)return false;
        Ok(pi.GetIpcSubscriber<Guid,string,string,string,string,int>("Penumbra.TrySetModSetting.V5").InvokeFunc(collection,directory,"",RefitModLayout.Sizes,size));
        return true;
    }

'''
    return once(text,'    private int FamilyPriority(',method+'    private int FamilyPriority(')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',required=True);parser.add_argument('--output',required=True);a=parser.parse_args();standalone(a.source,a.output)
