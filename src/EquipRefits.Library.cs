using System.Text.Json;
using Aetherform.Geometry;

namespace Aetherform;

internal sealed partial class EquipRefits
{
    internal required Func<Guid,bool> LibraryEnabled {get;init;}
    internal required Func<Guid,Dictionary<string,string>,ShapeRefit?> LibraryShape {get;init;}
    internal string LibraryStatus {get;private set;}="";
    private sealed record Library(uint[] Items,Dictionary<string,string>[] Shapes);
    private sealed record Piece(int Set,string Slot,int Variant);
    private Library? library;
    private Piece[] pieces=[];
    private int shapeIndex,pieceIndex,libraryErrors;
    private bool libraryJob;
    private long libraryPoll;
    private Guid libraryOwner;
    private string libraryRoot="",libraryVersion="",libraryRig="";
    private ShapeRefit? libraryFit;
    private readonly HashSet<string> examined=[];
    private void AdvanceLibrary()
    {
        if(++pieceIndex<pieces.Length)return;
        pieceIndex=0;shapeIndex++;libraryFit=null;
    }
    private Piece? ResolvePiece(uint item)
    {
        if(!data.GetExcelSheet<Lumina.Excel.Sheets.Item>().TryGetRow(item,out var row))return null;
        var slots=row.EquipSlotCategory.Value;
        string slot=slots.Body>0?"_top":slots.Legs>0?"_dwn":slots.Gloves>0?"_glv":slots.Feet>0?"_sho":"";
        int set=(ushort)row.ModelMain;
        return slot=="" || set is 0 or 279 or 9903 ? null:new(set,slot,(byte)(row.ModelMain>>16));
    }
    private int MaterialVariant(Piece piece)
    {
        // Item.ModelMain identifies an IMC row. Its material may be shared.
        var imc=data.GetFile($"chara/equipment/e{piece.Set:D4}/e{piece.Set:D4}.imc")?.Data;
        if(imc is not {Length:>=4})return Math.Max(1,piece.Variant);
        int mask=BitConverter.ToUInt16(imc,2),part=piece.Slot switch{"_top"=>1,"_glv"=>2,"_dwn"=>3,_=>4};
        int columns=System.Numerics.BitOperations.PopCount((uint)mask);
        int column=System.Numerics.BitOperations.PopCount((uint)(mask&((1<<part)-1)));
        int offset=4+6*(piece.Variant*columns+column);
        return (mask&(1<<part))!=0 && offset<imc.Length && imc[offset]!=0?imc[offset]:1;
    }
    private bool AlreadyInstalled(string root,string dir,string size,string shape,string revision)
    {
        var folder=Path.Combine(root,dir);
        if(!installed.ContainsKey(dir)||!File.Exists(Path.Combine(folder,"meta.json")))return false;
        using var doc=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder,"meta.json")));
        var meta=doc.RootElement;
        return RefitModLayout.HasSize(meta,size,shape,revision,folder);
    }
    private void ProcessLibrary(Snapshot current)
    {
        var source=pi.GetIpcSubscriber<string>("Aetherloom.RefitLibrary.V1");
        if(!source.HasFunction){LibraryStatus="Waiting for Aetherloom testing.";return;}
        if(libraryOwner!=current.Collection||libraryRoot!=current.Root||libraryRig!=current.Rig.Revision)libraryPoll=0;
        if(Environment.TickCount64>=libraryPoll)
        {
            var json=source.InvokeFunc();
            if(string.IsNullOrEmpty(json)){LibraryStatus="Waiting for the wardrobe.";return;}
            var version=Hash(json+current.Collection+current.Root+current.Rig.Revision+current.Shape+runtime.Generation+classifications.Generation+customCurrent.CatalogRevision);
            if(libraryVersion!=version)
            {
                var input=JsonSerializer.Deserialize<Library>(json)!;
                pieces=input.Items.Select(ResolvePiece).OfType<Piece>().DistinctBy(p=>(p.Set,p.Slot)).ToArray();
                library=input;libraryOwner=current.Collection;libraryRoot=current.Root;libraryRig=current.Rig.Revision;
                libraryVersion=version;shapeIndex=pieceIndex=libraryErrors=0;libraryFit=null;examined.Clear();
            }
            libraryPoll=Environment.TickCount64+15000;
        }
        if(library==null||pieces.Length==0||library.Shapes.Length==0){LibraryStatus="No supported design items or appearances.";return;}
        if(shapeIndex>=library.Shapes.Length){LibraryStatus=$"Library checked. {libraryErrors} skipped or declined.";return;}
        LibraryStatus=$"Appearance {shapeIndex+1}/{library.Shapes.Length}, gear {pieceIndex+1}/{pieces.Length}.";
        var state=library.Shapes[shapeIndex];
        try{libraryFit??=LibraryShape(current.Collection,state);}
        catch(Exception ex)
        {
            log.Warning(ex,"Cannot prepare Aetherloom appearance {Index}",shapeIndex+1);
            libraryErrors++;shapeIndex++;pieceIndex=0;return;
        }
        if(libraryFit is not {} fit){LibraryStatus+=" Preparing body.";return;}
        if(!byte.TryParse(state.GetValueOrDefault("$race"),out var race)||!byte.TryParse(state.GetValueOrDefault("$clan"),out var clan))
        {libraryErrors++;shapeIndex++;pieceIndex=0;libraryFit=null;return;}
        int wearer=VanillaToAetherform.Race(race,clan)-(fit.Race==201?0:100);
        var (shape,preset)=ShapeIdentity(fit,current.Rig.Revision);
        // Bound framework-thread metadata work even on a fully populated library.
        for(int n=0;n<8 && libraryFit!=null;n++)
        {
            var piece=pieces[pieceIndex];
            string folder=$"chara/equipment/e{piece.Set:D4}",slot=piece.Slot;
            if(fit.Layout!="female" && slot is "_glv" or "_sho"){AdvanceLibrary();continue;}
            string Model(int code)=>$"{folder}/model/c{code:D4}e{piece.Set:D4}{slot}.mdl";
            var code=new[]{wearer,(int)fit.Race,101}.Distinct().FirstOrDefault(c=>c>0&&data.FileExists(Model(c)));
            if(code==0){libraryErrors++;AdvanceLibrary();continue;}
            string path=Model(code),dir="AF Vanilla Fit "+Path.GetFileNameWithoutExtension(path);
            string identity=shape+"|"+path;
            if(examined.Contains(identity)||ProtectedOverride(dir)){AdvanceLibrary();continue;}
            customFits.Request(path);

            var entry=runtime.Get(path) with{Selection=fit,CaptureIndexMaps=assets=>
            {
                int variant=MaterialVariant(piece);
                using var doc=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(assets,"materials.json")));
                var paths=doc.RootElement.EnumerateArray().Select(r=>$"{folder}/material/v{variant:D4}/"+Path.GetFileName(r.GetProperty("path").GetString())).ToArray();
                return RefitIndexMaps.Capture(data.GameData,paths,assets,message=>log.Warning("{Message}",message));
            }};
            var item=new Item(path,code==101?Model(fit.Race):path,slot,(ushort)code,classifications.Get(path),
                CustomRevision:customCurrent.Revision([path]),Runtime:entry);
            try
            {
                if(AlreadyInstalled(current.Root,dir,Option(preset,shape,slot,item.Revision),shape,item.Revision))
                {examined.Add(identity);AdvanceLibrary();continue;}
                var snapshot=current with {Shape=shape,Preset=preset,ChestOption=fit.Layout,LegOption=fit.Layout,
                    Targets=ShapeTargets(fit),LegOptions=[],Morph=fit.Morph,Items=[item],Key=identity};
                names??=GarmentFit.ItemLookup(data,log);
                jobStop=CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
                var token=jobStop.Token;
                job=Task.Run(()=>Generate(snapshot,token),token);
                libraryJob=true;
                return;
            }
            catch(Exception ex){log.Warning(ex,"Cannot queue library model {Path}",path);libraryErrors++;AdvanceLibrary();}
        }
    }
}
