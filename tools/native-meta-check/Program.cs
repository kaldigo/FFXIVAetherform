using System.Reflection;
using System.Runtime.Loader;

string native=Path.GetFullPath(args[0]);
AssemblyLoadContext.Default.Resolving+=(_,name)=>
{
    foreach(string folder in new[]{native,Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),"XIVLauncher/addon/Hooks/dev")})
    {string path=Path.Combine(folder,name.Name+".dll");if(File.Exists(path))return AssemblyLoadContext.Default.LoadFromAssemblyPath(path);}
    return null;
};
var assembly=AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.Combine(native,"Penumbra.dll"));
var convert=assembly.GetType("Penumbra.Api.Api.MetaApi",true)!.GetMethod("ConvertManips",BindingFlags.NonPublic|BindingFlags.Static)!;
object?[] values=[File.ReadAllText(args[1]),null,(byte)255];
if(!(bool)convert.Invoke(null,values)!)throw new Exception("Installed Penumbra rejected managed body manipulations.");
int count=(int)values[1]!.GetType().GetProperty("Count")!.GetValue(values[1])!;
if(count<1)throw new Exception("Manipulation payload was empty.");
Console.WriteLine($"Installed Penumbra accepted {count} body manipulations, IPC payload version {values[2]}.");
