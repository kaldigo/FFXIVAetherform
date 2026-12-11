using Aetherform;

string root=Path.Combine(Path.GetTempPath(),"af-wardrobe-metadata-"+Guid.NewGuid().ToString("N"));
Directory.CreateDirectory(root);
try
{
    foreach(string mod in new[]{"AF Body","Proteus Output"})
    {
        Directory.CreateDirectory(Path.Combine(root,mod));
        File.WriteAllText(Path.Combine(root,mod,"meta.json"),"{\"Name\":\""+mod+"\",\"DefaultData\":{\"Files\":{}}}");
    }
    var index=new WardrobeMetadataIndex();
    string Revision(params string[] mods)=>index.Revision(root,mods.Length==0?["AF Body","Proteus Output"]:mods);
    void Check(bool value,string reason){if(!value)throw new Exception(reason);}
    string initial=Revision();string file=Path.Combine(root,"Proteus Output","meta.json"),contents=File.ReadAllText(file);
    for(int poll=0;poll<30;poll++)
    {
        File.WriteAllText(file,contents);File.SetLastWriteTimeUtc(file,DateTime.UtcNow.AddSeconds(poll+1));
        Check(Revision("Proteus Output","AF Body")==initial,"Identical managed-output rewrite or mod enumeration order invalidated the appearance.");
    }
    File.WriteAllText(file,contents.Replace("\"Files\":{}","\"Files\":{\"chara/test.mtrl\":\"new.mtrl\"}"));
    string changed=Revision();Check(changed!=initial,"A real redirect change was missed.");
    Check(Revision()==changed,"Unchanged redirects did not settle.");
    string group=Path.Combine(root,"AF Body","group_001.json");File.WriteAllText(group,"{}");
    string added=Revision();Check(added!=changed,"New gear option group was missed.");
    File.Delete(group);Check(Revision()==changed,"Removing an option group did not restore its previous identity.");
    Check(Revision("AF Body")!=changed,"Removing an installed mod did not invalidate its resources.");
    Console.WriteLine("Passed 30 unchanged managed-output rewrite cycles, mod-order stability, real redirect changes and group/mod additions/removals.");
}
finally{Directory.Delete(root,true);}
