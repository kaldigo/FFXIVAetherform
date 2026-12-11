using System.Text.Json;
using System.Text.Json.Nodes;
using Aetherform;

internal static class PresetLayoutCheck
{
    private static void Check(bool condition,string message){if(!condition)throw new Exception(message);}
    private static PresetBook Copy(PresetBook book)=>JsonSerializer.Deserialize<PresetBook>(JsonSerializer.Serialize(book))!;
    internal static void Run()
    {
        const string retiredStripe="aetherform.integration.aetherstripe";
        var before=new PresetBook();var preset=before.Add("Everyday");preset.Physics=[0,1];preset.Body["Chest - Smallclothes"]=["Yiggle - Medium"];
        preset.Integration(retiredStripe).Managed=true;
        var a=Guid.NewGuid();var b=Guid.NewGuid();before.Assignments[a]=preset.Id;before.Assignments[b]=preset.Id;
        var after=Copy(before);after.Items[preset.Id].Physics[0]=1;
        Check(!PresetPlan.BodyChanged(before,after),"Physics-only Apply requested a body rebuild/reload.");
        Check(PresetPlan.Affected(before,after,[a,b]).ToHashSet().SetEquals([a,b]),"A shared preset did not update every assigned collection.");
        after=Copy(before);after.Items[preset.Id].Integration(retiredStripe).Enabled=true;
        Check(!PresetPlan.BodyChanged(before,after)&&PresetPlan.Affected(before,after,[a,b]).Length==2,"Integration changes touched body metadata or missed assigned collections.");
        after=Copy(before);after.Items[preset.Id].Customise=new(){SourceId="template:test",Name="Waist",Bones=new(){["j_kosi"]=new(){Scaling=new(1,1,1.03f)}}};
        Check(PresetPlan.BodyChanged(before,after)&&PresetPlan.Affected(before,after,[a,b]).Length==2,"Geometry morph did not invalidate both body and assigned refits.");
        var morphCopy=Copy(after);morphCopy.Items[preset.Id].Customise!.Bones["j_kosi"].Scaling=new(1,1,1.05f);
        Check(after.Items[preset.Id].Customise!.Bones["j_kosi"].Scaling.Z==1.03f,"Copied morph shares mutable bone instructions.");
        Check(PresetPlan.BodyChanged(after,before),"Removing the morph did not restore the base-body target.");
        after=Copy(before);after.Items[preset.Id].Refits=false;
        Check(!PresetPlan.BodyChanged(before,after)&&PresetPlan.Affected(before,after,[a,b]).Length==2,"Automatic-refit settings rebuilt the body or missed collections.");
        after=Copy(before);after.Assignments[a]=null;
        Check(!PresetPlan.BodyChanged(before,after)&&PresetPlan.Affected(before,after,[a,b]).SequenceEqual([a]),"Disabling a collection affected the wrong collection or rebuilt the body.");
        after=Copy(before);after.Items[preset.Id].Nails.Finger1="#FF0000";Check(PresetPlan.BodyChanged(before,after),"Nail colors did not schedule material updates.");
        var copy=after.Add("Copy",after.Items[preset.Id]);copy.Body["Chest - Smallclothes"][0]="Yiggle - Large";copy.Integration(retiredStripe).Managed=false;
        Check(after.Items[preset.Id].Body["Chest - Smallclothes"][0]=="Yiggle - Medium"&&after.Items[preset.Id].Integration(retiredStripe).Managed,"Copy shares mutable preset data.");
        after.Remove(preset.Id,copy.Id);Check(after.Assignments[a]==copy.Id&&after.Assignments[b]==copy.Id,"Removing an assigned preset did not reassign collections.");
        bool rejected=false;try{after.Remove(copy.Id,null);}catch(InvalidDataException){rejected=true;}Check(rejected,"The last preset could be removed.");
        var multi=new JsonObject{["Groups"]=new JsonArray(new JsonObject{["Name"]="Fingernail Options - Smallclothes",["Type"]="Imc",["DefaultSettings"]=1,["Options"]=new JsonArray(new JsonObject{["Name"]="Painted Nails",["AttributeMask"]=48})})};
        var catalog=new BodyConfiguration(multi);Check(catalog.Groups[0].Multiple&&catalog.Migrate(new Dictionary<string,List<string>>()).Choices[catalog.Groups[0].Name].SequenceEqual(["Painted Nails"]),"Native IMC nail controls did not retain their bitmask defaults.");
        // Two DT dye channels, diffuse half floats, and untouched bytes outside the modified fields.
        var material=new byte[16+4+2176+8];BitConverter.GetBytes((ushort)2176).CopyTo(material,6);material[15]=4;BitConverter.GetBytes(0xCu).CopyTo(material,16);
        for(int row=0;row<32;row++){for(int component=0;component<3;component++)BitConverter.GetBytes((Half).5f).CopyTo(material,20+row*64+component*2);BitConverter.GetBytes(1u|((uint)(row%2)<<27)).CopyTo(material,20+2048+row*4);}
        var painted=NailMaterials.Recolor(material,"#FF0000","#00FF00");
        Check((float)BitConverter.ToHalf(painted,20)==1&&(float)BitConverter.ToHalf(painted,22)==0&&(float)BitConverter.ToHalf(painted,20+64+2)==1,"Picker colors were not assigned to the two authored dye channels.");
        Check((BitConverter.ToUInt32(painted,20+2048)&1)==0&&painted.Length==material.Length,"Equipment dye can override picker colors or recoloring changed the material layout.");
        Check((float)BitConverter.ToHalf(material,20)==.5f,"Recoloring mutated the source material.");
        var keep=(byte[])material.Clone();for(int row=0;row<32;row++){Array.Copy(painted,20+row*64,keep,20+row*64,6);Array.Copy(painted,20+2048+row*4,keep,20+2048+row*4,4);}Check(keep.SequenceEqual(painted),"Recoloring changed shader, texture, or non-diffuse fields.");
        Console.WriteLine("Shared presets, collection planning, physics-only isolation, copy/removal, native nail controls, color tables and legacy recovery data preservation passed.");
    }
}
