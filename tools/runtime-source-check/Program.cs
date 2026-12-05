using Aetherform.Geometry;
if(args[0]=="--bodies"){AnalyzedWriter.InspectBodies(args[1]);return;}
if(args[0]=="--write-analyzed"){AnalyzedWriter.Write(args[1]);return;}
Console.WriteLine(RuntimeSource.Inspect(Path.GetFullPath(args[0]),Path.GetFullPath(args[1])));
