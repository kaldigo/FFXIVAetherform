using System.Numerics;
using AetherglassUI;
using Dalamud.Bindings.ImGui;

namespace Aetherform;

// Used by both the plugin and the standalone visual review.
internal sealed class BodyEditor
{
    private readonly SettingsPage body=new();
    internal BodyEditor(){body.SetCollapsed("advanced",true);}
    private static string Option(IReadOnlyDictionary<string,List<string>> draft,string name)=>draft.GetValueOrDefault(name)?.FirstOrDefault()??"";
    private static void Choice(string id,string value,string[] options,Action<string> change)
    {
        string next=ChoiceControls.Select(id,value,options.Select(o=>new ChoiceOption(o,BodySelection.Clean(o))).ToArray());
        if(next!=value)change(next);
    }

    private static void Part(BodyConfiguration catalog,Dictionary<string,List<string>> draft,string part,Func<string,bool> filter)
    {
        var options=BodySelection.Options(catalog,part);string current=BodySelection.Pick(draft,part);
        string? next=options.Where(filter).OrderBy(o=>Math.Abs(Array.IndexOf(BodySelection.Sizes,BodySelection.Size(o))-Array.IndexOf(BodySelection.Sizes,BodySelection.Size(current)))).FirstOrDefault();
        if(next!=null)BodySelection.Set(catalog,draft,part,next);
    }
    internal void Draw(BodyConfiguration catalog,Dictionary<string,List<string>> draft)
    {
        Setting Generic(BodyConfiguration.Group group,string? label=null)=>new(group.Name,label??group.Name,
            ()=>Choice("##choice",Option(draft,group.Name),group.Options,v=>draft[group.Name]=[v]));
        var shape=new List<Setting>();
        if(BodySelection.Options(catalog,"Chest").Length>0)
            shape.Add(new("breasts","Breast size",()=>
            {
                string current=BodySelection.Pick(draft,"Chest");bool buff=current.Contains("Buff",StringComparison.Ordinal);
                var sizes=BodySelection.Sizes.Where(size=>BodySelection.Options(catalog,"Chest").Any(o=>BodySelection.Size(o)==size&&o.Contains("Buff",StringComparison.Ordinal)==buff)).ToArray();
                var result=ChoiceControls.SelectAndCheck("breasts",BodySelection.Size(current),sizes.Select(v=>new ChoiceOption(v,v)).ToArray(),"Buff",buff,
                    BodySelection.Options(catalog,"Chest").Any(o=>o.Contains("Buff",StringComparison.Ordinal)!=buff));
                if(result.Choice!=BodySelection.Size(current)||result.Checked!=buff)
                    Part(catalog,draft,"Chest",o=>BodySelection.Size(o)==result.Choice&&o.Contains("Buff",StringComparison.Ordinal)==result.Checked);
            }));
        if(BodySelection.Options(catalog,"Legs").Length>0)
        {
            shape.Add(new("butt","Butt size",()=>
            {
                string current=BodySelection.Pick(draft,"Legs");var sizes=BodySelection.Options(catalog,"Legs").Select(BodySelection.Size).Distinct().OrderBy(s=>Array.IndexOf(BodySelection.Sizes,s)).ToArray();
                Choice("##butt",BodySelection.Size(current),sizes,size=>Part(catalog,draft,"Legs",o=>BodySelection.Size(o)==size&&BodySelection.Anatomy(o)==BodySelection.Anatomy(current)));
            }));
            shape.Add(new("anatomy","Genital shape",()=>
            {
                string current=BodySelection.Pick(draft,"Legs");var shapes=BodySelection.Options(catalog,"Legs").Where(o=>BodySelection.Size(o)==BodySelection.Size(current)).Select(BodySelection.Anatomy).Distinct().Order().ToArray();
                Choice("##anatomy",BodySelection.Anatomy(current),shapes,value=>Part(catalog,draft,"Legs",o=>BodySelection.Size(o)==BodySelection.Size(current)&&BodySelection.Anatomy(o)==value));
            },Detail:"A, B and C change anatomy, not butt size."));
        }
        if(catalog.Groups.FirstOrDefault(g=>g.Name=="Leg Options") is {} modifiers)
            shape.Add(new("modifiers","Leg shape",()=>
            {
                ChoiceControls.Checks("modifiers",modifiers.Options.Select(name=>new CheckOption(name,name,draft[modifiers.Name].Contains(name))).ToArray(),
                    (name,value)=>{if(value)draft[modifiers.Name].Add(name);else draft[modifiers.Name].Remove(name);});
            }));
        var replacements=new Setting("replacement","Replace outfits",()=>
        {
            ChoiceControls.Checks("outfits",new[]{BodySelection.Smallclothes,BodySelection.Emperors}.Select(key=>new CheckOption(key,key.Replace("Replace ","",StringComparison.Ordinal),BodySelection.Enabled(draft,key))).ToArray(),
                (key,value)=>draft[key]=[value?"On":"Off"]);
        });
        var groups=new List<AetherglassUI.Group>{new("shape","Body shape",new Topic("Shape",shape.ToArray())),new("replacement","Clothing replacements",new Topic("Outfits",replacements))};
        var advanced=catalog.Groups.Where(g=>g.Page==0&&!g.Name.Contains("nail Options",StringComparison.Ordinal)&&g.Name!="Required Files"&&!BodySelection.IsPart(g.Name)&&g.Name is not ("Leg Options" or "Skin Materials" or "Fur Materials")).Select(g=>Generic(g,g.Name=="Yet Another Skeleton"?"Skeleton":g.Name)).ToArray();
        if(advanced.Length>0)groups.Add(new("advanced","Skeleton and seams",new Topic("Setup",advanced)));
        body.Draw("body-settings",groups,false);
    }
}
