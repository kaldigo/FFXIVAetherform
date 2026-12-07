using System.Numerics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.IO.Compression;
using System.Text.Json;
using System.Text.Json.Nodes;
using AetherglassUI;
using AetherglassUI.Preview;
using Dalamud.Bindings.ImGui;

// Exercises the actual plugin page methods with isolated example state. Never constructs the
// plugin, connects to Dalamud/Penumbra, or writes the user's configuration.
internal static class Program
{
    [STAThread] private static void Main(string[] args)
    {
        ApplicationConfiguration.Initialize();
        try{Application.Run(new Preview(args[0],args[1],args[2],args.Contains("--compact")));}
        catch(Exception ex){File.WriteAllText(args[2]+".error.txt",ex.ToString());Environment.ExitCode=1;}
    }
}
internal sealed class Preview:Form
{
    private readonly object plugin;
    private readonly WindowShell shell=new();
    private readonly string capture;
    private readonly System.Windows.Forms.Timer timer=new(){Interval=30};
    private GlSurface? surface;
    private int frame;
    private readonly bool overlayPicker;
    private ImTextureID mark;
    private static readonly Assembly assembly=typeof(Aetherform.Plugin).Assembly;
    private static readonly BindingFlags flags=BindingFlags.Instance|BindingFlags.Static|BindingFlags.Public|BindingFlags.NonPublic;
    private static Type Type(string name)=>assembly.GetType("Aetherform."+name)!;
    private static object New(string name,params object[] values)=>Activator.CreateInstance(Type(name),flags,null,values,null)!;
    private static object? Call(object target,string name,params object[] values)=>target.GetType().GetMethod(name,flags)!.Invoke(target,values);
    private static void Field(object target,string name,object? value)=>target.GetType().GetField(name,flags)!.SetValue(target,value);
    private static void Prop(object target,string name,object? value)=>target.GetType().GetProperty(name,flags)!.SetValue(target,value);
    private static object Get(object target,string name)=>target.GetType().GetProperty(name,flags)!.GetValue(target)!;
    private Action Draw(string name)
    {
        var draw=typeof(Aetherform.Plugin).GetMethod(name,flags)!.CreateDelegate<Action>(plugin);
        return name=="DrawOverlays"&&overlayPicker?()=>{if(frame==1)Call(plugin,"OpenOverlayPicker");draw();if(frame>=3&&!ImGui.IsPopupOpen("overlay-picker"))throw new InvalidOperationException("Overlay picker did not stay open.");}:draw;
    }
    internal Preview(string package,string page,string capture,bool compact)
    {
        overlayPicker=page=="overlays-picker";if(overlayPicker)page="overlays";
        this.capture=capture;ClientSize=compact?new Size(480,820):new Size(760,900);Text="Aetherform layout review";
        SetStyle(ControlStyles.Opaque|ControlStyles.UserPaint|ControlStyles.AllPaintingInWmPaint,true);
        plugin=RuntimeHelpers.GetUninitializedObject(typeof(Aetherform.Plugin));
        using var zip=ZipFile.OpenRead(package);using var reader=new StreamReader(zip.GetEntry("meta.json")!.Open());
        var metadata=JsonNode.Parse(reader.ReadToEnd())!.AsObject();
        Type("BodySetup").GetMethod("RequireSlots",flags)!.Invoke(null,[metadata]);
        Type("NailExtension").GetMethod("Apply",flags)!.Invoke(null,[metadata]);
        var catalog=New("BodyConfiguration",metadata);var migration=Call(catalog,"Migrate",new Dictionary<string,List<string>>())!;
        var choices=(Dictionary<string,List<string>>)Get(migration,"Choices");
        Type("BodySelection").GetMethod("Unify",flags)!.Invoke(null,[catalog,choices]);
        foreach(string name in choices.Keys.Where(n=>n.StartsWith("Fingernail Options")||n.StartsWith("Toenail Options")).ToArray())choices[name]=["Painted Nails"];
        var bank=New("PhysicsBank","",Path.GetTempPath());var physics=(int[])Get(bank,"Defaults");
        var book=New("PresetBook");var preset=Call(book,"Add","Everyday",null!)!;Prop(preset,"Body",choices);Prop(preset,"Physics",physics);
        var copy=Call(book,"Add","Posing",preset)!;Prop(book,"Selected",Get(preset,"Id"));
        var collection=Guid.Parse("eac7c541-d6ae-4017-8edf-28b000f2535d");var second=Guid.NewGuid();
        var assignments=(Dictionary<Guid,Guid?>)Get(book,"Assignments");assignments[collection]=(Guid)Get(preset,"Id");assignments[second]=null;
        var mods=Array.CreateInstance(Type("Plugin+IntegrationMod"),2);
        string[] ids=["aetherform.integration.aetherstripe","aetherform.integration.aethertuft"];
        for(int i=0;i<2;i++)
        {
            string id=ids[i],name=i==0?"Aetherstripe":"Aethertuft",group=i==0?"Face and body mark color":"Ear tips";
            string[] options=i==0?["Hair","Highlights","Sun Light","Sun Dark","Moon Two-tone","Moon Muted","Moon Light"]:["Original dark tips","No tip darkening","Highlight-coloured tips"];
            var integration=Call(preset,"Integration",id)!;Prop(integration,"Managed",true);Prop(integration,"Enabled",true);Prop(integration,"ModIdentity",name);Prop(integration,"Choice",options[0]);
            mods.SetValue(New("Plugin+IntegrationMod",id,name,name,name,new Dictionary<string,string[]>{{group,options},{"Earring fit",["Aetherform / YAS / IVCS skeleton"]}}),i);
        }
        if(page=="overlays")
        {
            var assets=New("AppearanceAssets",Path.GetFullPath("assets/appearance.zip"),Path.GetFullPath("artifacts/ui-preview-assets"),CancellationToken.None);
            Field(plugin,"appearance",assets);Field(plugin,"appearanceStatus","");Field(plugin,"overlaySearch","");
            var definitions=(System.Collections.IEnumerable)Get(Get(assets,"Manifest"),"Overlays");
            var selected=(System.Collections.IDictionary)Get(preset,"Overlays");
            foreach(var definition in definitions)
            {
                string id=(string)Get(definition!,"Id");if(id is not ("clan-marks" or "jxt-rosebud"))continue;
                var choice=Call(definition!,"NewChoice")!;Prop(choice,"Enabled",true);Prop(choice,"Color",id=="clan-marks"?"Moon Two-tone":"Custom");selected[id]=choice;
            }
        }
        var profiles=New("Profiles");Prop(profiles,"Presets",JsonSerializer.Deserialize(JsonSerializer.Serialize(book),Type("PresetBook"))!);
        var fits=RuntimeHelpers.GetUninitializedObject(Type("EquipRefits"));Field(fits,"queue",New("RefitQueue"));Field(fits,"<Status>k__BackingField","");
        Field(plugin,"profiles",profiles);Field(plugin,"editBook",book);Field(plugin,"bodyCatalog",catalog);Field(plugin,"bodyEditor",New("BodyEditor"));Field(plugin,"detailsPage",new SettingsPage());Field(plugin,"physicsPage",new SettingsPage());Field(plugin,"integrationsPage",new SettingsPage());
        var installationPage=new SettingsPage();installationPage.SetCollapsed("advanced",true);installationPage.SetCollapsed("migration",true);Field(plugin,"installationPage",installationPage);
        Field(plugin,"bank",bank);Field(plugin,"draft",physics);Field(plugin,"fits",fits);Field(plugin,"integrationMods",mods);Field(plugin,"integrationLinks",new Dictionary<string,string>());Field(plugin,"installedIntegrationChoices",new Dictionary<string,string>{{"Aetherstripe","Aetherstripe"},{"Aethertuft","Aethertuft"}});
        Field(plugin,"presetName","");Field(plugin,"status","");Field(plugin,"bodyMigrationNotes",Array.Empty<string>());Field(plugin,"body","Aetherform");Field(plugin,"installedBodyVersion","0.3.1 + nails");
        Field(plugin,"selected",collection);Field(plugin,"collections",new Dictionary<Guid,string>{{collection,"Default"},{second,"Screenshots"}});
        Field(plugin,"bodyRelease",Type("BodySetup").GetField("Package",flags)!.GetValue(null));
        shell.Selected=page;shell.Close=()=>Close();shell.Dock=Draw("DrawPresetFooter");shell.DockHeight=PresetFooter.Height(ClientSize.Width-32);
        if(page=="overlays")shell.BackdropSampler=typeof(Aetherform.Plugin).GetMethod("OverlayBackdrop",flags)!.CreateDelegate<Func<Vector2,Vector3>>();
        timer.Tick+=(_,_)=>{using var graphics=CreateGraphics();OnPaint(new PaintEventArgs(graphics,ClientRectangle));};
    }
    protected override CreateParams CreateParams{get{var p=base.CreateParams;p.ClassStyle|=0x20;return p;}}
    protected override unsafe void OnShown(EventArgs e)
    {
        base.OnShown(e);ImGui.CreateContext();var io=ImGui.GetIO();io.IniFilename=null;io.Fonts.AddFontFromFileTTF(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Fonts),"segoeui.ttf"),16);
        surface=new(Handle);using var stream=assembly.GetManifestResourceStream("Aetherform.mark.png")!;using var bitmap=new Bitmap(stream);var bytes=new byte[bitmap.Width*bitmap.Height*4];int n=0;
        for(int y=0;y<bitmap.Height;y++)for(int x=0;x<bitmap.Width;x++){var c=bitmap.GetPixel(x,y);bytes[n++]=c.R;bytes[n++]=c.G;bytes[n++]=c.B;bytes[n++]=c.A;}
        mark=surface.Upload(bitmap.Width,bitmap.Height,bytes,false);timer.Start();
    }
    protected override void OnPaint(PaintEventArgs e)
    {
        if(surface==null)return;
        var io=ImGui.GetIO();io.DisplaySize=new(ClientSize.Width,ClientSize.Height);io.DeltaTime=1/30f;
        ImGui.NewFrame();
        ImGui.SetNextWindowPos(Vector2.Zero);ImGui.SetNextWindowSize(io.DisplaySize);WindowShell.PushHostStyle();
        ImGui.Begin("Aetherform preview",WindowShell.HostFlags|ImGuiWindowFlags.NoMove|ImGuiWindowFlags.NoResize|ImGuiWindowFlags.NoSavedSettings);
        try{shell.Draw("Aetherform","",[
            new Destination("body","Body","",Draw("DrawBody")){DrawIcon=PageIcons.For(PageIcon.Body)},
            new Destination("details","Body detail","",Draw("DrawDetails")){DrawIcon=PageIcons.For(PageIcon.Details)},
            new Destination("overlays","Overlays","",Draw("DrawOverlays")){DrawIcon=(p,s,c)=>Call(plugin,"DrawOverlayIcon",p,s,c)},
            new Destination("physics","Physics","",Draw("DrawPhysics")){DrawIcon=PageIcons.For(PageIcon.Physics)},
            new Destination("refits","Installation & refits","",Draw("DrawInstallation")){DrawIcon=PageIcons.For(PageIcon.Refits)},
            new Destination("integrations","Integrations","",Draw("DrawIntegrations")){DrawIcon=PageIcons.For(PageIcon.Integrations)}],
            (p,s)=>ImGui.GetWindowDrawList().AddImage(mark,p,p+new Vector2(s),new Vector2(.1f),new Vector2(.9f)));}
        finally{ImGui.End();WindowShell.PopHostStyle();}
        ImGui.Render();surface.Paint(ClientSize.Width,ClientSize.Height);
        if(++frame==(overlayPicker?8:4)){surface.Capture(capture,ClientSize.Width,ClientSize.Height);BeginInvoke(Close);}
    }
    protected override void OnFormClosed(FormClosedEventArgs e){timer.Dispose();surface?.Dispose();ImGui.DestroyContext();base.OnFormClosed(e);}
}
