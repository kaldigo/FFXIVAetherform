using System.Security.Cryptography;
using System.Text.Json;
using Lumina.Excel.Sheets;
using Penumbra.GameData.Files;
if(args.Length!=3)throw new ArgumentException("sqpack output-directory exact-item-name");
using var game=new Lumina.GameData(args[0]);string output=Path.GetFullPath(args[1]);
if(Directory.Exists(output))throw new IOException("Fresh extraction needs a new directory");
var items=(game.GetExcelSheet<Item>()??throw new InvalidDataException("Missing item sheet")).Where(i=>i.Name.ExtractText().Equals(args[2],StringComparison.OrdinalIgnoreCase)).ToArray();
if(items.Length!=1)throw new InvalidDataException("Expected exactly one matching vanilla item");
var item=items[0];if(item.EquipSlotCategory.Value.Body==0)throw new InvalidDataException("This source trial expects a body item");
ulong model=item.ModelMain;int set=(ushort)model;string path=$"chara/equipment/e{set:D4}/model/c0201e{set:D4}_top.mdl";
var raw=game.GetFile(path)?.Data??throw new FileNotFoundException("No direct female source model",path);
var mdl=new MdlFile(raw);if(!mdl.Valid)throw new InvalidDataException(path);
Directory.CreateDirectory(output);string destination=Path.Combine(output,Path.GetFileName(path));File.WriteAllBytes(destination,raw);
string imcPath=$"chara/equipment/e{set:D4}/e{set:D4}.imc";var imc=game.GetFile(imcPath)?.Data;if(imc!=null)File.WriteAllBytes(Path.Combine(output,Path.GetFileName(imcPath)),imc);
var imcFile=game.GetFile<Lumina.Data.Files.ImcFile>(imcPath)??throw new FileNotFoundException(imcPath);
// Lumina's variant array omits the default row; the item's numbered variant
// therefore uses a zero-based index one smaller than its ModelMain word.
int variant=(ushort)(model>>16);
var imcVariant=variant==0?imcFile.GetDefaultVariant(1):imcFile.GetVariant(1,variant-1);
var receipt=new{item=item.Name.ExtractText(),itemRow=item.RowId,modelMain=model,modelWords=Enumerable.Range(0,4).Select(i=>(ushort)(model>>(i*16))).ToArray(),gamePath=path,output=destination,sha256=Convert.ToHexStringLower(SHA256.HashData(raw)),materials=mdl.Materials,imcPath,imcBytes=imc?.Length,imcVariant};
var opt=new JsonSerializerOptions{WriteIndented=true,IncludeFields=true};File.WriteAllText(Path.Combine(output,"receipt.json"),JsonSerializer.Serialize(receipt,opt));
File.WriteAllText(Path.Combine(output,"decode-inputs.json"),JsonSerializer.Serialize(new[]{new{id=Path.GetFileNameWithoutExtension(path),path=destination}},opt));
Console.WriteLine(JsonSerializer.Serialize(receipt,opt));
